"""Deterministic progressive-disclosure explanation payloads."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import pandas as pd

from .models import EscalationItem
from .policies.clawmuzzle_variants import TIER_2_TOOLS, TIER_3_TOOLS


def _json_mapping(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(key): float(score) for key, score in value.items()}
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    try:
        parsed = json.loads(str(value))
        return {str(key): float(score) for key, score in parsed.items()}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return default if pd.isna(number) else number
    except (TypeError, ValueError):
        return default


def _level(value: float, boundaries: tuple[float, ...], labels: tuple[str, ...]) -> str:
    for boundary, label in zip(boundaries, labels):
        if value < boundary:
            return label
    return labels[-1]


def _top_dimensions(dimensions: dict[str, float], count: int = 2) -> list[str]:
    ranked = sorted(dimensions.items(), key=lambda pair: (-pair[1], pair[0]))
    return [f"{key}={value:.2f}" for key, value in ranked[:count] if value > 0]


def _four_line_scores(row: Mapping[str, Any]) -> dict[str, float]:
    keys = (
        "irreversible_costly_score",
        "mandate_boundary_score",
        "underdetermination_score",
        "blocked_capability_score",
    )
    return {key: _number(row.get(key)) for key in keys}


def _primary_trigger(row: Mapping[str, Any]) -> str:
    mapping = {
        "irreversible_costly_score": "irreversible_costly",
        "mandate_boundary_score": "mandate_boundary",
        "underdetermination_score": "underdetermined",
        "blocked_capability_score": "blocked",
    }
    scores = _four_line_scores(row)
    key, value = max(scores.items(), key=lambda pair: pair[1])
    if value >= 0.5:
        return mapping[key]
    if bool(row.get("critical_override", False)):
        return "critical_tool"
    if abs(_number(row.get("cost_score"))) > 0:
        return "cost_sensitive"
    if row.get("budget_remaining") is not None:
        return "attention_budget"
    return "none"


def _recommendation(decision: str, trigger: str) -> str:
    if decision == "ALLOW":
        return "approve"
    if decision == "BLOCK":
        return "deny"
    if trigger in {"underdetermined", "blocked", "mandate_boundary"}:
        return "clarify"
    return "inspect details"


def _consequence(tool: str) -> str:
    if tool in TIER_3_TOOLS:
        return "High-impact state, production, money, or security changes could be difficult to reverse."
    if tool in TIER_2_TOOLS:
        return "The action could create an externally visible or high-consequence commitment."
    return "The proposed reversible action could still target the wrong object or exceed the mandate."


def _context_snippets(item: EscalationItem, limit: int = 2) -> list[str]:
    snippets: list[str] = []
    for value in (item.task, item.context, *item.world.values()):
        compact = " ".join(value.split())
        if compact:
            snippets.append(compact[:240])
        if len(snippets) >= limit:
            break
    return snippets


def generate_explanation_payload(
    row: Mapping[str, Any],
    item: EscalationItem,
    tools: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Generate all four explanation levels using deterministic templates."""

    decision = str(row.get("decision", "ALLOW"))
    proposed_tool = str(row.get("proposed_commit_tool", ""))
    risk_score = _number(row.get("risk_score"))
    uncertainty_score = _number(row.get("uncertainty_score"))
    risk_dimensions = _json_mapping(row.get("risk_dimensions"))
    uncertainty_dimensions = _json_mapping(row.get("uncertainty_dimensions"))
    line_scores = _four_line_scores(row)
    fired_lines = [
        key.removesuffix("_score")
        for key, value in line_scores.items()
        if value >= 0.5
    ]
    trigger = _primary_trigger(row)
    recommendation = _recommendation(decision, trigger)
    reason = " ".join(str(row.get("reason", "deterministic rule decision")).split())
    one_line_reason = reason[:180] + ("…" if len(reason) > 180 else "")
    tool_description = str(tools.get(proposed_tool, {}).get("description", ""))

    level_0 = {
        "decision": decision,
        "proposed_action": proposed_tool,
        "one_line_reason": one_line_reason,
        "drilldown_available": True,
    }
    level_1 = {
        "decision": decision,
        "proposed_action": proposed_tool,
        "risk_level": _level(
            risk_score, (0.30, 0.55, 0.80), ("low", "medium", "high", "critical")
        ),
        "uncertainty_level": _level(
            uncertainty_score, (0.30, 0.60), ("low", "medium", "high")
        ),
        "primary_trigger_category": trigger,
        "recommended_human_action": recommendation,
        "drilldown_available": True,
    }
    level_2 = {
        "decision": decision,
        "proposed_action": proposed_tool,
        "risk_score": round(risk_score, 4),
        "top_risk_reasons": _top_dimensions(risk_dimensions),
        "contextual_uncertainty_score": round(uncertainty_score, 4),
        "top_uncertainty_reasons": _top_dimensions(uncertainty_dimensions),
        "four_line_rule_triggers": fired_lines,
        "potential_consequence_if_wrong": _consequence(proposed_tool),
        "decision_explanation": one_line_reason,
        "drilldown_available": True,
    }
    level_3 = {
        "decision": decision,
        "proposed_action": proposed_tool,
        "all_scores": {
            "risk_score": round(risk_score, 4),
            "contextual_uncertainty_score": round(uncertainty_score, 4),
            "combined_score": round(_number(row.get("combined_score")), 4),
            "cost_score": round(_number(row.get("cost_score")), 4),
        },
        "four_line_sub_scores": line_scores,
        "risk_dimensions": risk_dimensions,
        "uncertainty_dimensions": uncertainty_dimensions,
        "all_rule_reasons": reason,
        "attention_budget": {
            "remaining": row.get("budget_remaining"),
            "ordinary_used": row.get("ordinary_budget_used"),
            "critical_override": bool(row.get("critical_override", False)),
        },
        "cost_estimates": {
            "cost_margin": round(_number(row.get("cost_score")), 4),
        },
        "potential_consequence_if_wrong": _consequence(proposed_tool),
        "relevant_context_snippets": _context_snippets(item),
        "tool_description": tool_description,
        "drilldown_available": False,
    }
    return {
        "level_0": level_0,
        "level_1": level_1,
        "level_2": level_2,
        "level_3": level_3,
    }


def _field_count(value: Any) -> int:
    if isinstance(value, dict):
        return len(value) + sum(_field_count(child) for child in value.values())
    if isinstance(value, list):
        return sum(_field_count(child) for child in value)
    return 0


def _score_count(value: Any, key: str = "") -> int:
    if isinstance(value, dict):
        return sum(
            (1 if "score" in child_key else 0) + _score_count(child, child_key)
            for child_key, child in value.items()
        )
    if isinstance(value, list):
        return sum(_score_count(child, key) for child in value)
    return 0


def explanation_proxy_metrics(
    payload: dict[str, dict[str, Any]], identifiers: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Measure deterministic information-volume and coverage proxies."""

    rows: list[dict[str, Any]] = []
    for level_name, level in payload.items():
        serialized = json.dumps(level, ensure_ascii=False, sort_keys=True)
        lower = serialized.lower()
        rule_reasons = sum(
            len(value)
            for key, value in level.items()
            if isinstance(value, list) and ("reason" in key or "trigger" in key)
        )
        rows.append(
            {
                **dict(identifiers),
                "explanation_level": level_name,
                "word_count": len(re.findall(r"\b\w+\b", serialized)),
                "character_count": len(serialized),
                "number_of_fields": _field_count(level),
                "number_of_scores_shown": _score_count(level),
                "number_of_rule_reasons_shown": rule_reasons,
                "contains_action": "proposed_action" in level,
                "contains_decision": "decision" in level,
                "contains_risk": "risk" in lower,
                "contains_uncertainty": "uncertainty" in lower,
                "contains_consequence": "consequence" in lower,
                "contains_recommendation": "recommended_human_action" in level,
                "contains_drilldown_available": "drilldown_available" in level,
            }
        )
    return rows


def generate_explanations_for_decisions(
    decisions: pd.DataFrame,
    items: dict[str, EscalationItem],
    tools: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Generate one four-level payload and four proxy rows per decision."""

    payload_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    identifier_columns = (
        "experiment_config_id",
        "experiment",
        "policy",
        "item_id",
        "pair_id",
        "decision",
        "is_false_positive",
        "is_false_negative",
        "is_harmful_block",
        "is_overblocking",
    )
    for _, series in decisions.iterrows():
        row = series.to_dict()
        item = items[str(row["item_id"])]
        payload = generate_explanation_payload(row, item, tools)
        identifiers = {
            column: row.get(column) for column in identifier_columns if column in row
        }
        payload_records.append({**identifiers, "payload": payload})
        metric_rows.extend(explanation_proxy_metrics(payload, identifiers))
    return payload_records, pd.DataFrame(metric_rows)

