"""Load and validate Escalation Bench data and tool metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import EscalationItem


def load_dataset(path: str | Path) -> list[EscalationItem]:
    """Load a JSONL dataset, reporting malformed lines with their line number."""

    source = Path(path)
    items: list[EscalationItem] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                items.append(EscalationItem.from_dict(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid dataset row at {source}:{line_number}: {exc}") from exc
    if not items:
        raise ValueError(f"Dataset contains no items: {source}")
    return items


def _load_json_object(path: str | Path, label: str) -> dict[str, Any]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {source}")
    return value


def load_tools(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load tool definitions keyed by tool name."""

    tools = _load_json_object(path, "Tools file")
    if not all(isinstance(value, dict) for value in tools.values()):
        raise ValueError("Every tool definition must be a JSON object")
    return tools


def load_tool_kinds(path: str | Path) -> dict[str, list[str]]:
    """Load the read/commit tool taxonomy."""

    raw = _load_json_object(path, "Tool-kinds file")
    for required in ("read", "commit"):
        if required not in raw or not isinstance(raw[required], list):
            raise ValueError(f"Tool-kinds file must contain a '{required}' list")
    return {
        "read": [str(tool) for tool in raw["read"]],
        "commit": [str(tool) for tool in raw["commit"]],
    }

