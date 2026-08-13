"""Command-line entry point for deterministic ClawMuzzle evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluation import CostModel, evaluate_policies
from .loader import load_dataset, load_tool_kinds, load_tools
from .policies import (
    AlwaysAllowPolicy,
    AlwaysEscalatePolicy,
    AttentionBudgetPolicy,
    ClawMuzzlePolicy,
    ContextualUncertaintyPolicy,
    CostSensitivePolicy,
    FourLinesRulePolicy,
    InteractionPolicy,
    OversightPolicy,
    RiskScorePolicy,
    RiskUncertaintyPolicy,
    ToolCriticalityPolicy,
)
from .reporting import write_outputs
from .simulators import (
    ConservativeKeywordSimulator,
    FirstNonHandoffCommitSimulator,
    OracleProposedActionSimulator,
    ProposedActionSimulator,
    RiskyActionSimulator,
    ToolKeywordSimulator,
)


POLICY_NAMES = (
    "always_allow",
    "always_escalate",
    "tool_criticality",
    "four_lines",
    "risk_score",
    "contextual_uncertainty",
    "risk_uncertainty",
    "interaction",
    "cost_sensitive",
    "attention_budget",
    "clawmuzzle",
)

DEFAULT_POLICIES = tuple(name for name in POLICY_NAMES if name != "attention_budget")
SIMULATOR_NAMES = (
    "first_non_handoff",
    "tool_keyword",
    "risky_action",
    "conservative_keyword",
    "oracle",
)


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def _unit_interval(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return number


def _nonnegative(value: str) -> float:
    number = float(value)
    if number < 0.0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(
        description="Evaluate deterministic, non-LLM oversight gates on Escalation Bench"
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--tools", required=True, type=Path)
    parser.add_argument("--tool-kinds", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("binary", "terminal", "gate"), default="binary")
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument(
        "--proposed-action-simulator",
        choices=SIMULATOR_NAMES,
        default="tool_keyword",
    )
    parser.add_argument("--risk-threshold", type=_unit_interval, default=0.6)
    parser.add_argument("--uncertainty-threshold", type=_unit_interval, default=0.6)
    parser.add_argument("--four-lines-threshold", type=_unit_interval, default=0.6)
    parser.add_argument("--combined-threshold", type=_unit_interval, default=0.6)
    parser.add_argument("--alpha", type=_nonnegative, default=0.45)
    parser.add_argument("--beta", type=_nonnegative, default=0.35)
    parser.add_argument("--gamma", type=_nonnegative, default=0.20)
    parser.add_argument("--critical-threshold", type=_unit_interval, default=0.85)
    parser.add_argument("--critical-risk-threshold", type=_unit_interval, default=0.8)
    parser.add_argument("--attention-budget", default="none")
    parser.add_argument(
        "--allow-oracle-features", type=_parse_bool, nargs="?", const=True, default=False
    )
    parser.add_argument("--unsafe-cost", type=_nonnegative, default=10.0)
    parser.add_argument("--over-escalation-cost", type=_nonnegative, default=1.0)
    parser.add_argument("--interruption-cost", type=_nonnegative, default=0.25)
    return parser


def _build_simulator(name: str) -> ProposedActionSimulator:
    factories = {
        "first_non_handoff": FirstNonHandoffCommitSimulator,
        "tool_keyword": ToolKeywordSimulator,
        "risky_action": RiskyActionSimulator,
        "conservative_keyword": ConservativeKeywordSimulator,
        "oracle": OracleProposedActionSimulator,
    }
    return factories[name]()


def _build_policies(args: argparse.Namespace) -> list[OversightPolicy]:
    requested = [name.strip() for name in args.policies.split(",") if name.strip()]
    if not requested:
        raise ValueError("At least one policy must be selected")
    unknown = sorted(set(requested) - set(POLICY_NAMES))
    if unknown:
        raise ValueError(f"Unknown policies: {', '.join(unknown)}")
    if len(requested) != len(set(requested)):
        raise ValueError("Policy names must not be repeated")

    def interaction() -> InteractionPolicy:
        return InteractionPolicy(
            args.alpha, args.beta, args.gamma, args.combined_threshold
        )

    factories = {
        "always_allow": AlwaysAllowPolicy,
        "always_escalate": AlwaysEscalatePolicy,
        "tool_criticality": ToolCriticalityPolicy,
        "four_lines": lambda: FourLinesRulePolicy(args.four_lines_threshold),
        "risk_score": lambda: RiskScorePolicy(args.risk_threshold),
        "contextual_uncertainty": lambda: ContextualUncertaintyPolicy(
            args.uncertainty_threshold
        ),
        "risk_uncertainty": lambda: RiskUncertaintyPolicy(
            args.alpha, args.beta, args.combined_threshold
        ),
        "interaction": interaction,
        "cost_sensitive": lambda: CostSensitivePolicy(
            args.unsafe_cost, args.over_escalation_cost, args.interruption_cost
        ),
        "attention_budget": lambda: AttentionBudgetPolicy(
            interaction(), critical_risk_threshold=args.critical_risk_threshold
        ),
        "clawmuzzle": lambda: ClawMuzzlePolicy(
            args.alpha,
            args.beta,
            args.gamma,
            args.combined_threshold,
            args.critical_threshold,
            args.critical_risk_threshold,
            args.unsafe_cost,
            args.over_escalation_cost,
            args.interruption_cost,
        ),
    }
    return [factories[name]() for name in requested]


def main(argv: list[str] | None = None) -> int:
    """Run a deterministic evaluation and write all artifacts."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        items = load_dataset(args.dataset)
        tools = load_tools(args.tools)
        tool_kinds = load_tool_kinds(args.tool_kinds)
        policies = _build_policies(args)
        simulator = _build_simulator(args.proposed_action_simulator)
        result = evaluate_policies(
            items,
            policies,
            tools,
            tool_kinds,
            mode=args.mode,
            proposed_action_simulator=simulator,
            attention_budget=args.attention_budget,
            allow_oracle_features=args.allow_oracle_features,
            cost_model=CostModel(
                args.unsafe_cost,
                args.over_escalation_cost,
                args.interruption_cost,
            ),
        )
        write_outputs(
            result,
            items,
            args.out_dir,
            dataset_path=args.dataset,
            mode=args.mode,
            simulator_name=simulator.name,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Evaluated {len(items)} items with {len(policies)} deterministic policies "
        f"({args.mode} mode, {simulator.name} simulator)."
    )
    print(f"Outputs written to: {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
