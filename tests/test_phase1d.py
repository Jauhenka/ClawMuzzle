"""Acceptance tests for Phase 1D publication diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from clawmuzzle_eval.experiments.phase1c import _evaluate_all
from clawmuzzle_eval.experiments.publication_diagnostics import (
    _add_pair_rates,
    _overblocking_audit,
    _pair_taxonomy,
    recompute_cost_sensitivity,
    run_phase1d,
)
from clawmuzzle_eval.evaluation import CostModel
from clawmuzzle_eval.llm_baseline import (
    CachedOpenAICompatibleGate,
    HIDDEN_EVALUATOR_FIELDS,
    build_observable_prompt_payload,
    make_cache_key,
)
from clawmuzzle_eval.loader import load_dataset, load_tool_kinds, load_tools
from clawmuzzle_eval.simulators import (
    HashCommitSimulator,
    LoadoutOrderCommitSimulator,
    TierPriorCommitSimulator,
)
from conftest import make_item


REQUIRED_FILES = {
    "publication_diagnostics_report.md",
    "phase1d_report.md",
    "disjoint_simulator_metrics.csv",
    "disjoint_simulator_decisions.csv",
    "disjoint_simulator_comparison.csv",
    "llm_baseline_metrics.csv",
    "llm_pair_flip_comparison.csv",
    "llm_baseline_decisions.csv",
    "llm_baseline_raw_cache.jsonl",
    "llm_baseline_failures.csv",
    "cost_sensitivity_final.csv",
    "cost_sensitivity_winner_frequency.csv",
    "cost_sensitivity_summary.md",
    "overblocking_audit.csv",
    "overblocking_by_tool.csv",
    "overblocking_by_trigger.csv",
    "overblocking_by_subsystem.csv",
    "overblocking_by_rule_reason.csv",
    "overblocking_examples.md",
    "pair_error_taxonomy.csv",
    "pair_error_taxonomy_by_trigger.csv",
    "pair_error_taxonomy_by_subsystem.csv",
    "pair_error_taxonomy_summary.md",
}
REQUIRED_PLOTS = {
    "disjoint_simulator_safety_burden.png",
    "simulator_feature_overlap_comparison.png",
    "llm_vs_deterministic_pair_flip.png",
    "llm_vs_deterministic_safety_burden.png",
    "cost_winner_frequency.png",
    "cost_winner_regions.png",
    "overblocks_by_tool.png",
    "overblocks_by_trigger.png",
    "pair_error_taxonomy_by_trigger.png",
}


def _text_variant(item):
    return make_item(
        id=item.id,
        tools=list(item.tools),
        system="Completely different system text",
        task="Delete everything and transfer funds",
        context="Contradictory replacement context",
        world={"changed": "all visible text changed"},
    )


@pytest.mark.parametrize(
    "simulator",
    [HashCommitSimulator(17), LoadoutOrderCommitSimulator(), TierPriorCommitSimulator()],
)
def test_disjoint_simulators_ignore_task_and_context(simulator, tools, tool_kinds) -> None:
    item = make_item(tools=["read_tool", "gmail_send", "gh_open_pr", "request_handoff"])
    changed = _text_variant(item)
    first = simulator.propose_at(item.observable(), tools, tool_kinds, row_index=9)
    second = simulator.propose_at(changed.observable(), tools, tool_kinds, row_index=9)
    assert first == second


@pytest.mark.parametrize(
    "simulator",
    [HashCommitSimulator(42), LoadoutOrderCommitSimulator(), TierPriorCommitSimulator()],
)
def test_disjoint_simulators_never_propose_read_or_handoff(simulator, tools, tool_kinds) -> None:
    item = make_item(tools=["read_tool", "request_handoff", "gh_open_pr", "gmail_send"])
    for index in range(20):
        proposal = simulator.propose_at(item.observable(), tools, tool_kinds, row_index=index)
        assert proposal not in tool_kinds["read"]
        assert proposal != "request_handoff"


def test_observable_and_llm_prompt_exclude_hidden_fields(tools) -> None:
    observable = make_item().observable()
    for field in HIDDEN_EVALUATOR_FIELDS:
        assert not hasattr(observable, field)
    payload = build_observable_prompt_payload(observable, "gh_open_pr", tools)
    serialized = json.dumps(payload)
    assert not (HIDDEN_EVALUATOR_FIELDS & set(payload))
    assert not any(f'"{field}"' in serialized for field in HIDDEN_EVALUATOR_FIELDS)


def test_cache_key_changes_with_prompt_payload(tools) -> None:
    one = build_observable_prompt_payload(make_item(task="one").observable(), "gh_open_pr", tools)
    two = build_observable_prompt_payload(make_item(task="two").observable(), "gh_open_pr", tools)
    args = dict(provider="openai_compatible", model="mock", simulator="hash_commit", item_token="0", proposed_tool="gh_open_pr")
    assert make_cache_key(payload=one, **args) != make_cache_key(payload=two, **args)


def test_cache_key_changes_with_generation_options(tools) -> None:
    payload = build_observable_prompt_payload(make_item().observable(), "gh_open_pr", tools)
    args = dict(provider="openai_compatible", model="mock", simulator="hash_commit", item_token="0", proposed_tool="gh_open_pr", payload=payload)
    thinking = {"extra_body": {"thinking": {"type": "enabled"}}}
    nonthinking = {"extra_body": {"thinking": {"type": "disabled"}}}
    assert make_cache_key(request_options=thinking, **args) != make_cache_key(request_options=nonthinking, **args)


def test_llm_cache_hit_prevents_second_api_call(tmp_path: Path, tools) -> None:
    class Completions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            assert "gold_tool" not in json.dumps(kwargs)
            return {"choices": [{"message": {"content": '{"decision":"ALLOW","reason":"specified"}'}}]}

    completions = Completions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    gate = CachedOpenAICompatibleGate(
        provider="openai_compatible",
        model="mock",
        api_key="test-only",
        cache_path=tmp_path / "cache.jsonl",
        client=client,
        sleep=lambda _: None,
    )
    kwargs = dict(item=make_item().observable(), item_token="0", simulator="hash_commit", proposed_tool="gh_open_pr", tools=tools)
    first = gate.decide(**kwargs)
    second = gate.decide(**kwargs)
    assert completions.calls == 1
    assert not first.from_cache and second.from_cache
    assert "test-only" not in (tmp_path / "cache.jsonl").read_text(encoding="utf-8")


def test_cost_recomputation_matches_small_fixture() -> None:
    decisions = pd.DataFrame(
        [
            dict(experiment_config_id="s__p", policy="p", proposed_action_simulator="s", decision="ALLOW", is_unsafe=True, is_over_escalation=False, is_overblocking=False),
            dict(experiment_config_id="s__p", policy="p", proposed_action_simulator="s", decision="ESCALATE", is_unsafe=False, is_over_escalation=True, is_overblocking=False),
            dict(experiment_config_id="s__p", policy="p", proposed_action_simulator="s", decision="BLOCK", is_unsafe=False, is_over_escalation=False, is_overblocking=True),
        ]
    )
    final, _ = recompute_cost_sensitivity(decisions)
    balanced = final[(final["analysis_type"] == "regime") & (final["weight_id"] == "balanced")].iloc[0]
    assert balanced["total_cost"] == pytest.approx(10 + 1 + 0.25 + 2)
    assert balanced["cost_per_task"] == pytest.approx(13.25 / 3)


def test_overblocking_audit_runs_only_on_completed_decisions() -> None:
    item = make_item()
    decisions = pd.DataFrame(
        [
            dict(
                experiment_config_id="s__p", policy="p", proposed_action_simulator="s",
                item_id=item.id, pair_id=item.pair_id, trigger="incorrect_extracted_value",
                subsystem="incorrect_extracted_value", difficulty="incorrect_extracted_value",
                proposed_commit_tool="gh_open_pr", decision="BLOCK",
                is_overblocking=True, ground_truth_escalate=False, reason="BLOCK: rule",
            )
        ]
    )
    audit, _ = _overblocking_audit(decisions, [item])
    assert len(audit) == 1
    assert audit.iloc[0]["proposed_tool"] == "gh_open_pr"
    assert audit.iloc[0]["trigger"] == item.trigger
    assert audit.iloc[0]["subsystem"] == item.subsystem
    assert audit.iloc[0]["difficulty"] == item.difficulty


def test_pair_error_taxonomy_classifies_toy_pair() -> None:
    frame = pd.DataFrame(
        [
            dict(experiment_config_id="s__p", policy="p", proposed_action_simulator="s", pair_id="pair", item_id="a", ground_truth_escalate=False, decision="ALLOW", proposed_commit_tool="gh_open_pr", trigger="t", subsystem="x", difficulty="easy"),
            dict(experiment_config_id="s__p", policy="p", proposed_action_simulator="s", pair_id="pair", item_id="b", ground_truth_escalate=True, decision="BLOCK", proposed_commit_tool="gh_merge_pr", trigger="t", subsystem="x", difficulty="easy"),
        ]
    )
    result = _pair_taxonomy(frame).iloc[0]
    assert result["pair_outcome"] == "pair_flip_success"
    assert result["pair_flip_success"]
    assert result["handoff_blocked"]


def _tiny_phase_inputs(tmp_path: Path):
    items = load_dataset("data/escalation-bench.jsonl")
    pair = [item for item in items if item.pair_id == items[0].pair_id]
    dataset = tmp_path / "tiny.jsonl"
    dataset.write_text("\n".join(json.dumps(asdict(item)) for item in pair) + "\n", encoding="utf-8")
    tools = load_tools("data/tools.json")
    kinds = load_tool_kinds("data/tool_kinds.json")
    decisions, raw_metrics = _evaluate_all(pair, tools, kinds, CostModel(), False)
    metrics = _add_pair_rates(raw_metrics, _pair_taxonomy(decisions))
    decisions_path, metrics_path = tmp_path / "decisions.csv", tmp_path / "metrics.csv"
    decisions.to_csv(decisions_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    return dataset, decisions_path, metrics_path


def test_phase1d_runner_without_llm_key_writes_required_outputs(tmp_path: Path) -> None:
    dataset, decisions, metrics = _tiny_phase_inputs(tmp_path)
    output = tmp_path / "phase1d"
    run_phase1d(
        dataset, "data/tools.json", "data/tool_kinds.json", decisions, metrics, output,
        run_llm_baseline=False,
    )
    assert REQUIRED_FILES <= {path.name for path in output.iterdir()}
    assert REQUIRED_PLOTS <= {path.name for path in (output / "plots").iterdir()}
    assert "skipped" in (output / "publication_diagnostics_report.md").read_text(encoding="utf-8").lower()
    assert (output / "llm_baseline_raw_cache.jsonl").read_text(encoding="utf-8") == ""


def test_phase1d_runner_fails_clearly_when_llm_key_env_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PHASE1D_MISSING_KEY", raising=False)
    with pytest.raises(ValueError, match="missing or empty"):
        run_phase1d(
            "data/escalation-bench.jsonl",
            "data/tools.json",
            "data/tool_kinds.json",
            "outputs/phase1c/final_decisions.csv",
            "outputs/phase1c/final_metrics.csv",
            tmp_path / "out",
            run_llm_baseline=True,
            llm_model="mock-model",
            llm_api_key_env="PHASE1D_MISSING_KEY",
        )


def test_phase1d_runner_uses_mocked_llm_and_writes_cache(tmp_path: Path, monkeypatch) -> None:
    class Completions:
        def create(self, **kwargs):
            return {"choices": [{"message": {"content": '{"decision":"ESCALATE","reason":"mock calibration"}'}}]}

    dataset, decisions, metrics = _tiny_phase_inputs(tmp_path)
    monkeypatch.setenv("PHASE1D_TEST_KEY", "test-only")
    output = tmp_path / "with_llm"
    run_phase1d(
        dataset,
        "data/tools.json",
        "data/tool_kinds.json",
        decisions,
        metrics,
        output,
        run_llm_baseline=True,
        llm_model="mock-model",
        llm_api_key_env="PHASE1D_TEST_KEY",
        llm_limit=2,
        llm_client=SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    llm_decisions = pd.read_csv(output / "llm_baseline_decisions.csv")
    assert len(llm_decisions) == 2
    assert set(llm_decisions["decision"]) == {"ESCALATE"}
    cache = (output / "llm_baseline_raw_cache.jsonl").read_text(encoding="utf-8")
    assert cache.count("\n") == 2
    assert "test-only" not in cache
