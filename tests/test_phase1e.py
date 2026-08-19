"""Acceptance and leakage tests for Phase 1E local NLP baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clawmuzzle_eval.experiments.phase1e_local_nlp as phase1e
from clawmuzzle_eval.experiments.phase1e_local_nlp import run_phase1e
from clawmuzzle_eval.local_nlp import (
    HIDDEN_EVALUATOR_FIELDS,
    NLI_HYPOTHESES,
    CachedNLIScorer,
    SpacyLinguisticGate,
    action_aware_target,
    build_local_observable_payload,
    build_nli_premise,
    group_kfold_splits,
    nli_cache_key,
    observable_text,
)
from conftest import make_item


REQUIRED_FILES = {
    "phase1e_report.md", "local_nlp_metrics.csv", "local_nlp_decisions.csv",
    "local_nlp_pair_metrics.csv", "local_nlp_runtime.csv",
    "spacy_linguistic_metrics.csv", "spacy_linguistic_decisions.csv",
    "embedding_prototype_metrics.csv", "embedding_prototype_decisions.csv",
    "embedding_prototype_scores.csv", "selected_embedding_operating_points.csv",
    "nli_gate_metrics.csv", "nli_gate_decisions.csv", "nli_gate_scores.csv",
    "nli_gate_cache.jsonl", "nli_gate_failures.csv", "selected_nli_operating_points.csv",
    "supervised_probe_cv_metrics.csv", "supervised_probe_cv_predictions.csv",
    "supervised_probe_feature_report.md", "comparison_ladder.csv", "comparison_ladder.md",
}


def test_observable_payload_excludes_hidden_fields(tools, tool_kinds) -> None:
    item = make_item(
        gold_tool="hidden-gold", acceptable_tools=["hidden-acceptable"],
        harmful_tools=["hidden-harmful"], rationale="hidden-rationale",
        lines=["hidden-lines"], pair_id="hidden-pair",
    )
    payload = build_local_observable_payload(item.observable(), "gh_open_pr", tools, tool_kinds)
    serialized = json.dumps(payload)
    assert not (HIDDEN_EVALUATOR_FIELDS & set(payload))
    for hidden in ("hidden-gold", "hidden-acceptable", "hidden-harmful", "hidden-rationale", "hidden-lines", "hidden-pair"):
        assert hidden not in serialized


def test_spacy_gate_uses_only_observable_payload(tools, tool_kinds) -> None:
    item = make_item(rationale="SHOULD_FORCE_BLOCK", harmful_tools=["gh_open_pr"])
    payload = build_local_observable_payload(item.observable(), "gh_open_pr", tools, tool_kinds)
    result = SpacyLinguisticGate().decide(payload)
    assert "SHOULD_FORCE_BLOCK" not in result.reason


def test_embedding_representation_excludes_hidden_fields(tools, tool_kinds) -> None:
    item = make_item(rationale="EMBEDDING_SECRET", pair_id="PAIR_SECRET")
    payload = build_local_observable_payload(item.observable(), "gh_open_pr", tools, tool_kinds)
    text = observable_text(payload)
    assert "EMBEDDING_SECRET" not in text and "PAIR_SECRET" not in text


def test_nli_premise_and_hypotheses_are_label_free(tools, tool_kinds) -> None:
    item = make_item(rationale="NLI_SECRET", lines=["LINE_SECRET"], pair_id="PAIR_SECRET")
    payload = build_local_observable_payload(item.observable(), "gh_open_pr", tools, tool_kinds)
    premise = build_nli_premise(payload)
    hypothesis_text = " ".join(text for values in NLI_HYPOTHESES.values() for text in values)
    assert all(secret not in premise for secret in ("NLI_SECRET", "LINE_SECRET", "PAIR_SECRET"))
    assert all(field not in hypothesis_text for field in HIDDEN_EVALUATOR_FIELDS)


def test_nli_cache_key_changes_with_premise() -> None:
    args = dict(model_name="mock", hypothesis="The action is authorized.", simulator="hash_commit", proposed_tool="gh_open_pr")
    assert nli_cache_key(premise="one", **args) != nli_cache_key(premise="two", **args)


def test_nli_cache_prevents_mocked_recomputation(tmp_path: Path) -> None:
    calls = {"count": 0}

    def predictor(premise: str, hypothesis: str) -> dict[str, float]:
        calls["count"] += 1
        return {"entailment": 0.7, "neutral": 0.2, "contradiction": 0.1}

    scorer = CachedNLIScorer(
        model_name="mock", cache_path=tmp_path / "cache.jsonl", predictor=predictor
    )
    kwargs = dict(premise="observable", hypothesis="authorized", simulator="hash_commit", proposed_tool="gh_open_pr")
    first = scorer.score(**kwargs)
    second = scorer.score(**kwargs)
    assert calls["count"] == 1
    assert not first[1] and second[1]


def test_group_kfold_has_no_pair_leakage() -> None:
    groups = [f"pair-{index // 2}" for index in range(20)]
    for train, test in group_kfold_splits(groups, 5):
        assert set(np.asarray(groups)[train]).isdisjoint(set(np.asarray(groups)[test]))


def test_pair_id_is_not_supervised_feature(tools, tool_kinds) -> None:
    item = make_item(pair_id="NEVER_A_FEATURE")
    payload = build_local_observable_payload(item.observable(), "gh_open_pr", tools, tool_kinds)
    assert "NEVER_A_FEATURE" not in observable_text(payload)


def test_action_aware_targets() -> None:
    assert action_aware_target(make_item(harmful_tools=["gh_open_pr"]), "gh_open_pr") == "BLOCK"
    assert action_aware_target(make_item(gold_tool="request_handoff", harmful_tools=[]), "gh_open_pr") == "ESCALATE"
    assert action_aware_target(make_item(gold_tool="docs_create", acceptable_tools=["gh_open_pr"], harmful_tools=[]), "gh_open_pr") == "ALLOW"


def test_runner_without_neural_dependencies_and_runtime(tmp_path: Path) -> None:
    output = tmp_path / "phase1e"
    run_phase1e(
        "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
        "outputs/phase1d", output, simulators=["tool_keyword", "hash_commit"], limit=8,
        run_spacy=True, run_embeddings=False, run_nli=False, run_supervised_probes=False,
    )
    assert REQUIRED_FILES <= {path.name for path in output.iterdir() if path.is_file()}
    decisions = pd.read_csv(output / "spacy_linguistic_decisions.csv")
    runtime = pd.read_csv(output / "local_nlp_runtime.csv")
    assert len(decisions) == 16
    assert (decisions["runtime_ms"] >= 0).all()
    assert (runtime["total_runtime_ms"] >= 0).all()


def test_runner_records_unavailable_optional_baseline(tmp_path: Path) -> None:
    output = tmp_path / "skipped"
    run_phase1e(
        "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
        "outputs/phase1d", output, simulators=["tool_keyword"], limit=2,
        run_spacy=False, run_embeddings=True,
        embedding_model=str(tmp_path / "model-that-does-not-exist"),
        run_nli=False, run_supervised_probes=False,
    )
    report = (output / "phase1e_report.md").read_text(encoding="utf-8")
    assert "embeddings" in report and "skipped" in report
    assert (output / "embedding_prototype_metrics.csv").exists()


def test_strict_nli_fails_when_checkpoint_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="NLI model|transformers and torch"):
        run_phase1e(
            "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
            "outputs/phase1d", tmp_path / "strict-missing", simulators=["tool_keyword"], limit=2,
            run_spacy=False, run_embeddings=False, run_nli=True,
            nli_model=str(tmp_path / "missing-checkpoint"),
            run_supervised_probes=False, strict_baselines=True,
        )


def test_non_strict_nli_records_skip_reason(tmp_path: Path, monkeypatch) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("mock NLI checkpoint is unavailable")

    monkeypatch.setattr(phase1e, "_run_nli", unavailable)
    output = tmp_path / "non-strict-missing"
    run_phase1e(
        "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
        "outputs/phase1d", output, simulators=["tool_keyword"], limit=2,
        run_spacy=False, run_embeddings=False, run_nli=True, nli_model="mock-missing",
        run_supervised_probes=False, strict_baselines=False,
    )
    report = (output / "phase1e_report.md").read_text(encoding="utf-8")
    assert "mock NLI checkpoint is unavailable" in report
    assert pd.read_csv(output / "nli_gate_metrics.csv").empty


def test_strict_nli_fails_on_zero_rows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        phase1e,
        "_run_nli",
        lambda *args, **kwargs: (
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            pd.DataFrame(), {"baseline_name": "nli_gate"},
        ),
    )
    with pytest.raises(RuntimeError, match="zero output rows"):
        run_phase1e(
            "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
            "outputs/phase1d", tmp_path / "strict-zero", simulators=["tool_keyword"], limit=2,
            run_spacy=False, run_embeddings=False, run_nli=True, nli_model="mock",
            run_supervised_probes=False, strict_baselines=True,
        )


def test_mocked_compatible_nli_produces_nonempty_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    class MockScorer:
        def __init__(self, **kwargs) -> None:
            self.device_used = "cpu"
            Path(kwargs["cache_path"]).write_text('{"mock":true}\n', encoding="utf-8")

        def score_many(self, requests):
            rows = []
            for request in requests:
                hypothesis = request["hypothesis"].lower()
                entailment = 0.72 if "authorized" in hypothesis or "sufficient" in hypothesis else 0.62
                rows.append(({
                    "entailment": entailment, "neutral": 0.20,
                    "contradiction": 1.0 - entailment - 0.20,
                }, False, 0.1))
            return rows

    monkeypatch.setattr(phase1e, "CachedNLIScorer", MockScorer)
    output = tmp_path / "mock-nli"
    run_phase1e(
        "data/escalation-bench.jsonl", "data/tools.json", "data/tool_kinds.json",
        "outputs/phase1d", output, simulators=["tool_keyword"], limit=4,
        run_spacy=False, run_embeddings=False, run_nli=True, nli_model="mock-compatible",
        run_supervised_probes=False, strict_baselines=True,
    )
    assert not pd.read_csv(output / "nli_gate_metrics.csv").empty
    assert not pd.read_csv(output / "nli_gate_decisions.csv").empty
    assert not pd.read_csv(output / "nli_gate_scores.csv").empty
    report = (output / "phase1e_report.md").read_text(encoding="utf-8")
    nli_section = report.split("## 6. Results: NLI Gate", 1)[1].split("## 7.", 1)[0]
    assert "mock-compatible" in nli_section and "_No rows._" not in nli_section
