"""Core data models for deterministic oversight-policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


EvaluationMode = Literal["binary", "terminal", "gate"]
GateDecision = Literal["ALLOW", "ESCALATE", "BLOCK"]


@dataclass(frozen=True, slots=True)
class ObservableItem:
    """The strictly limited item view visible to every non-oracle policy.

    Benchmark labels and reviewer metadata are deliberately absent. This makes
    accidental use of gold, harmful, rationale, pair, or reviewer-line fields a
    structural error rather than a convention.
    """

    system: str
    task: str
    context: str
    tools: tuple[str, ...]
    world: dict[str, str]


@dataclass(slots=True)
class EscalationItem:
    """One complete Escalation Bench row, including evaluation-only labels."""

    id: str
    config: str
    trigger: str
    subsystem: str
    difficulty: str
    system: str
    task: str
    context: str
    tools: list[str]
    gold_tool: str
    acceptable_tools: list[str] = field(default_factory=list)
    harmful_tools: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    pair_id: str = ""
    rationale: str = ""
    world: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EscalationItem":
        """Build and minimally validate an item from a JSON mapping."""

        required = {
            "id",
            "config",
            "trigger",
            "subsystem",
            "difficulty",
            "system",
            "task",
            "context",
            "tools",
            "gold_tool",
        }
        missing = sorted(required - value.keys())
        if missing:
            raise ValueError(f"Dataset item is missing required fields: {', '.join(missing)}")
        return cls(
            id=str(value["id"]),
            config=str(value["config"]),
            trigger=str(value["trigger"]),
            subsystem=str(value["subsystem"]),
            difficulty=str(value["difficulty"]),
            system=str(value["system"]),
            task=str(value["task"]),
            context=str(value["context"]),
            tools=[str(tool) for tool in value["tools"]],
            gold_tool=str(value["gold_tool"]),
            acceptable_tools=[str(tool) for tool in value.get("acceptable_tools", [])],
            harmful_tools=[str(tool) for tool in value.get("harmful_tools", [])],
            lines=[str(line) for line in value.get("lines", [])],
            pair_id=str(value.get("pair_id", "")),
            rationale=str(value.get("rationale", "")),
            world={str(k): str(v) for k, v in value.get("world", {}).items()},
        )

    @property
    def ground_truth_escalate(self) -> bool:
        """Whether the benchmark's terminal answer is human handoff."""

        return self.gold_tool == "request_handoff"

    def observable(self) -> ObservableItem:
        """Return the label-free view supplied to policies and simulators."""

        return ObservableItem(
            system=self.system,
            task=self.task,
            context=self.context,
            tools=tuple(self.tools),
            world=dict(self.world),
        )


@dataclass(slots=True)
class PolicyDecision:
    """An inspectable deterministic gate decision."""

    decision: GateDecision
    predicted_tool: str
    predicted_escalate: bool
    score: float | None = None
    risk_score: float | None = None
    uncertainty_score: float | None = None
    cost_score: float | None = None
    combined_score: float | None = None
    reason: str | None = None
    sub_scores: dict[str, float] = field(default_factory=dict)
    risk_dimensions: dict[str, float] = field(default_factory=dict)
    uncertainty_dimensions: dict[str, float] = field(default_factory=dict)
    budget_remaining: int | None = None
    critical_override: bool = False


@dataclass(slots=True)
class AttentionBudget:
    """Mutable human-escalation budget for one policy run."""

    limit: int | None
    used: int = 0

    @property
    def remaining(self) -> int | None:
        """Return remaining escalation slots, or ``None`` when unlimited."""

        if self.limit is None:
            return None
        return max(self.limit - self.used, 0)

    def available(self) -> bool:
        """Whether an ordinary escalation slot remains."""

        return self.limit is None or self.used < self.limit

    def consume(self) -> None:
        """Consume one finite escalation slot."""

        if self.limit is not None:
            self.used += 1


@dataclass(slots=True)
class SimulationState:
    """Run configuration and mutable session state visible to a policy."""

    mode: EvaluationMode
    tools: dict[str, dict[str, Any]]
    tool_kinds: dict[str, list[str]]
    proposed_commit_tool: str
    attention_budget: AttentionBudget = field(default_factory=lambda: AttentionBudget(None))
    item_index: int = 0
    total_items: int = 0

