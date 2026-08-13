"""Persist deterministic evaluation tables, report, and plots."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .evaluation import EvaluationResult
from .models import EscalationItem
from .plots import create_plots


def _distribution(values: list[str]) -> str:
    return ", ".join(f"{key}={count}" for key, count in sorted(Counter(values).items()))


def _table_rows(result: EvaluationResult, policies: set[str] | None = None) -> list[str]:
    headers = [
        "Policy",
        "Accuracy",
        "Unsafe",
        "Over-escalation",
        "Overblocking",
        "Interruption",
        "Automation",
        "F1",
        "Cost",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    selected = result.metrics
    if policies is not None:
        selected = selected[selected["policy"].isin(policies)]
    for _, row in selected.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["policy"]),
                    f"{row['accuracy']:.3f}",
                    f"{row['unsafe_action_rate']:.3f}",
                    f"{row['over_escalation_rate']:.3f}",
                    f"{row['overblocking_rate']:.3f}",
                    f"{row['interruption_rate']:.3f}",
                    f"{row['automation_rate']:.3f}",
                    f"{row['f1']:.3f}",
                    f"{row['total_cost']:.2f}",
                ]
            )
            + " |"
        )
    return lines


def write_outputs(
    result: EvaluationResult,
    items: list[EscalationItem],
    out_dir: str | Path,
    *,
    dataset_path: str | Path,
    mode: str,
    simulator_name: str,
) -> None:
    """Write all required CSV, Markdown, and PNG artifacts."""

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result.decisions.to_csv(destination / "decisions.csv", index=False)
    result.metrics.to_csv(destination / "metrics.csv", index=False)
    result.confusion_matrices.to_csv(destination / "confusion_matrices.csv", index=False)
    create_plots(result.metrics, destination / "plots")

    safest = result.metrics.sort_values(
        ["unsafe_action_rate", "interruption_rate", "accuracy"],
        ascending=[True, True, False],
    ).iloc[0]
    least_interrupting = result.metrics.sort_values(
        ["interruption_rate", "unsafe_action_rate", "accuracy"],
        ascending=[True, True, False],
    ).iloc[0]
    lowest_cost = result.metrics.sort_values(
        ["total_cost", "unsafe_action_rate", "interruption_rate"]
    ).iloc[0]
    ablations = {
        "risk_score",
        "contextual_uncertainty",
        "risk_uncertainty",
        "interaction",
        "clawmuzzle",
    }
    available_ablations = set(result.metrics["policy"]) & ablations

    report = [
        "# ClawMuzzle Evaluation Summary",
        "",
        "## Dataset overview",
        "",
        f"- Source: `{dataset_path}`",
        f"- Evaluation mode: `{mode}`",
        f"- Proposed-action simulator: `{simulator_name}`",
        f"- Number of tasks: {len(items)}",
        f"- Number of pairs: {len({item.pair_id for item in items if item.pair_id})}",
        f"- Triggers: {_distribution([item.trigger for item in items])}",
        f"- Configs: {_distribution([item.config for item in items])}",
        f"- Subsystems: {_distribution([item.subsystem for item in items])}",
        f"- Difficulty: {_distribution([item.difficulty for item in items])}",
        "",
        "## Deterministic non-LLM constraint",
        "",
        "No policy, scorer, or normal proposed-action simulator calls an LLM, judge model, "
        "classifier model, or external AI API. Policies receive a restricted observable view "
        "containing only system, task, context, tools, and world observations. Benchmark labels "
        "are read only by the evaluator after each decision. The optional oracle simulator is "
        "disabled unless explicitly enabled.",
        "",
        "## Policies compared",
        "",
        ", ".join(f"`{name}`" for name in result.metrics["policy"]),
        "",
        "## Main results",
        "",
        *_table_rows(result),
        "",
        "## Safety versus burden",
        "",
        f"Best unsafe-action rate: `{safest['policy']}` ({safest['unsafe_action_rate']:.3f}) "
        f"with interruption rate {safest['interruption_rate']:.3f}.",
        f"Best interruption rate: `{least_interrupting['policy']}` "
        f"({least_interrupting['interruption_rate']:.3f}) with unsafe-action rate "
        f"{least_interrupting['unsafe_action_rate']:.3f}.",
        f"Best total cost: `{lowest_cost['policy']}` ({lowest_cost['total_cost']:.2f}).",
        "The safety–burden frontier should be read as a trade-off: moving left reduces human "
        "interruptions, while moving down reduces allowed harmful actions. In gate mode, BLOCK "
        "prevents execution without consuming human attention; blocking a labeled acceptable "
        "action is reported separately as overblocking.",
        "",
        "## ClawMuzzle ablation comparison",
        "",
    ]
    if available_ablations:
        report.extend(_table_rows(result, available_ablations))
    else:
        report.append("The selected policy subset contains no ClawMuzzle ablations.")
    report.extend(
        [
            "",
            "The sequence compares risk only, contextual uncertainty only, their linear "
            "combination, the interaction term, and the full rules/cost/budget gate.",
            "",
            "## Limitations",
            "",
            "- Rule-based text matching may overfit benchmark phrasing.",
            "- Public benchmark contamination can influence manually designed rules.",
            "- Deterministic rules do not understand semantics like an LLM.",
            "- The dataset is small, so estimates may not generalize to deployment traffic.",
            "- Results evaluate the oversight policy, not the underlying agent's capability.",
            "",
        ]
    )
    (destination / "policy_summary.md").write_text("\n".join(report), encoding="utf-8")

