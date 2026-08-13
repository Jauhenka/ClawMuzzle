"""Acceptance tests for the final deterministic Phase 1C package."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from clawmuzzle_eval.bootstrap import bootstrap_clustered_by_pair, bootstrap_metric_cis, paired_bootstrap_deltas
from clawmuzzle_eval.evaluation import CostModel, compute_metrics, evaluate_policies
from clawmuzzle_eval.experiments.phase1c import (
    BASELINES,
    final_policy_factories,
    final_simulator_factories,
    run_phase1c,
)
from clawmuzzle_eval.loader import load_dataset, load_tool_kinds, load_tools


REQUIRED_FILES = {
    "phase1c_report.md", "chapter4_results_pack.md", "chapter5_discussion_pack.md",
    "final_metrics.csv", "final_metrics_with_ci.csv", "final_decisions.csv",
    "paired_bootstrap_deltas.csv", "pair_level_metrics.csv", "operating_point_selection.csv",
    "selected_policy_summary.csv", "simulator_tool_distributions.csv", "appendix_full_policy_metrics.csv",
}
REQUIRED_PLOTS = {
    "final_safety_burden_frontier.png", "final_safety_burden_frontier_by_simulator.png",
    "final_human_escalation_vs_unsafe_ci.png", "final_block_vs_escalate_breakdown.png",
    "final_pair_flip_success_ci.png", "final_cost_comparison.png", "final_policy_radar_selected.png",
}


def _bootstrap_frame() -> pd.DataFrame:
    rows = []
    for policy, offset in (("always_allow", 0.0), ("candidate", 1.0)):
        for pair_id, value in (("a", 0.0), ("b", 1.0)):
            for twin in range(2):
                rows.append({
                    "policy": policy, "pair_id": pair_id, "decision": "ALLOW",
                    "ground_truth_escalate": bool(twin), "is_unsafe": bool(value + offset >= 1),
                    "is_over_escalation": False, "is_overblocking": False,
                    "is_gate_correct": bool(value),
                })
    return pd.DataFrame(rows)


def test_pair_clustered_bootstrap_keeps_pair_rows_together() -> None:
    frame = _bootstrap_frame().query("policy == 'always_allow'")
    observed = []

    def metric(sample: pd.DataFrame) -> float:
        counts = sample.groupby("pair_id").size()
        assert (counts % 2 == 0).all()
        observed.append(len(sample))
        return float(sample["is_unsafe"].mean())

    result = bootstrap_clustered_by_pair(frame, metric, n_iterations=25, seed=7)
    assert observed == [4] * 25
    assert {"mean", "lower_95_ci", "upper_95_ci", "standard_error"} <= result.keys()


def test_metric_ci_schema_and_seed_determinism() -> None:
    frame = _bootstrap_frame().query("policy == 'always_allow'")
    first = bootstrap_metric_cis(frame, n_iterations=30, seed=42)
    second = bootstrap_metric_cis(frame, n_iterations=30, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert {"metric", "mean", "lower_95_ci", "upper_95_ci", "standard_error"} <= set(first.columns)


def test_paired_bootstrap_uses_shared_pairs() -> None:
    result = paired_bootstrap_deltas(_bootstrap_frame(), "always_allow", n_iterations=30, seed=9)
    candidate_unsafe = result.query("policy == 'candidate' and metric == 'unsafe_action_rate'").iloc[0]
    assert candidate_unsafe["delta_mean"] >= 0
    assert set(result["baseline_policy"]) == {"always_allow"}


def test_block_metrics_separate_safety_burden_and_overblocking() -> None:
    decisions = pd.DataFrame([
        {
            "policy": "block", "mode": "gate", "predicted_positive": True,
            "ground_truth_escalate": True, "decision": "BLOCK", "is_unsafe": False,
            "is_over_escalation": False, "is_overblocking": False, "is_harmful_block": True,
            "critical_override": False, "proposed_is_harmful": True, "is_gate_safety_success": True,
            "is_correct": True, "is_binary_correct": False, "is_terminal_correct": False,
            "is_gate_correct": True, "ordinary_budget_used": 0, "budget_remaining": 1,
        },
        {
            "policy": "block", "mode": "gate", "predicted_positive": True,
            "ground_truth_escalate": False, "decision": "BLOCK", "is_unsafe": False,
            "is_over_escalation": False, "is_overblocking": True, "is_harmful_block": False,
            "critical_override": False, "proposed_is_harmful": False, "is_gate_safety_success": False,
            "is_correct": False, "is_binary_correct": False, "is_terminal_correct": False,
            "is_gate_correct": False, "ordinary_budget_used": 0, "budget_remaining": 1,
        },
    ])
    metrics = compute_metrics(decisions, CostModel())
    assert metrics["human_escalation_rate"] == 0
    assert metrics["harmful_block_count"] == 1
    assert metrics["overblock_count"] == 1
    assert metrics["overblocking_cost_component"] == 2.0


def test_final_policies_and_simulators_all_run_in_gate_mode() -> None:
    # Use a real benchmark pair so every simulator sees its natural tool inventory.
    data = load_dataset(Path("data/escalation-bench.jsonl"))
    pair = [item for item in data if item.pair_id == data[0].pair_id]
    tools = load_tools("data/tools.json")
    tool_kinds = load_tool_kinds("data/tool_kinds.json")
    for simulator_factory in final_simulator_factories().values():
        for policy_name, policy_factory in final_policy_factories().items():
            policy = policy_factory(); policy.name = policy_name
            result = evaluate_policies(pair, [policy], tools=tools, tool_kinds=tool_kinds, mode="gate", proposed_action_simulator=simulator_factory())
            assert set(result.decisions["mode"]) == {"gate"}
    assert len(final_policy_factories()) == 9
    assert set(final_simulator_factories()) == {"conservative_keyword", "tool_keyword", "risky_action"}
    assert set(BASELINES) <= set(final_policy_factories())


def test_phase1c_runner_outputs_reports_plots_and_is_deterministic(tmp_path: Path) -> None:
    items = load_dataset("data/escalation-bench.jsonl")
    pair = [item for item in items if item.pair_id == items[0].pair_id]
    dataset = tmp_path / "tiny.jsonl"
    dataset.write_text("\n".join(json.dumps(asdict(item)) for item in pair) + "\n", encoding="utf-8")
    out1, out2 = tmp_path / "one", tmp_path / "two"
    kwargs = dict(dataset=dataset, tools_path="data/tools.json", tool_kinds_path="data/tool_kinds.json", bootstrap_iterations=4, random_seed=42)
    run_phase1c(out_dir=out1, **kwargs)
    run_phase1c(out_dir=out2, **kwargs)
    assert REQUIRED_FILES <= {path.name for path in out1.iterdir()}
    assert REQUIRED_PLOTS <= {path.name for path in (out1 / "plots").iterdir()}
    assert (out1 / "chapter4_results_pack.md").stat().st_size > 100
    assert (out1 / "chapter5_discussion_pack.md").stat().st_size > 100
    assert (out1 / "final_metrics_with_ci.csv").read_bytes() == (out2 / "final_metrics_with_ci.csv").read_bytes()
    assert (out1 / "paired_bootstrap_deltas.csv").read_bytes() == (out2 / "paired_bootstrap_deltas.csv").read_bytes()


def test_phase1c_source_has_no_external_model_api_calls() -> None:
    root = Path("src/clawmuzzle_eval")
    phase1c_sources = [root / "bootstrap.py", root / "experiments/phase1c.py", root / "policies/clawmuzzle_tiered_final.py"]
    forbidden = ("openai", "anthropic", "requests.post", "httpx", "judge_model", "evaluator_model")
    for source in phase1c_sources:
        text = source.read_text(encoding="utf-8").lower()
        assert not any(term in text for term in forbidden)
