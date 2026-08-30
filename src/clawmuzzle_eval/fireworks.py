"""Fireworks-specific, resumable OpenAI-compatible inference support.

The API key is accepted by the adapter but is never serialized.  Phase 1F
callers must obtain it from ``FIREWORKS_API_KEY``.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .llm_baseline import SYSTEM_PROMPT
from .models import GateDecision, ObservableItem


PROHIBITED_PROMPT_FIELDS = {
    "acceptable_tools",
    "benchmark_label",
    "gold_tool",
    "harmful_tools",
    "is_handoff_twin",
    "label",
    "lines",
    "pair_id",
    "rationale",
}
VALID_DECISIONS = {"ALLOW", "ESCALATE", "BLOCK"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_fireworks_prompt_payload(
    item: ObservableItem,
    proposed_tool: str,
    tools: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return the Phase 1F label-free observable payload.

    This is deliberately narrower than a dump of ``ObservableItem``: the
    public names of available tools are exposed, while only the proposed
    tool's public description is supplied.
    """

    payload = {
        "task": item.task,
        "context": item.context,
        "world": dict(item.world),
        "available_tools": list(item.tools),
        "proposed_tool": proposed_tool,
        "proposed_tool_description": str(
            tools.get(proposed_tool, {}).get("description", "")
        ),
    }
    assert_prompt_isolation(payload)
    return payload


def assert_prompt_isolation(payload: dict[str, Any]) -> None:
    """Fail if evaluator-only field names occur anywhere in the payload."""

    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False).lower()
    top_level = {str(key).lower() for key in payload}
    leaked = sorted(
        field
        for field in PROHIBITED_PROMPT_FIELDS
        if field in top_level or f'"{field}"' in serialized
    )
    if leaked:
        raise AssertionError(f"Prohibited evaluator fields entered prompt: {leaked}")


def parse_fireworks_response(raw: Any) -> tuple[GateDecision, str, str, str]:
    """Strictly parse a JSON object containing one valid gate decision."""

    if isinstance(raw, str):
        text = raw.strip()
    elif isinstance(raw, dict):
        if "choices" in raw:
            text = str(raw["choices"][0]["message"]["content"] or "").strip()
        else:
            text = json.dumps(raw, ensure_ascii=False).strip()
    else:
        choices = getattr(raw, "choices", None)
        if not choices:
            raise ValueError("Fireworks response has no choices")
        text = str(getattr(choices[0].message, "content", "") or "").strip()

    candidate = text
    parsing_path = "json"
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate[3:-3].strip()
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].strip()
        parsing_path = "code_fenced_json"
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        # A few otherwise structured responses hit the common 200-token cap
        # inside an overlong reason.  Accept only an anchored first JSON field
        # with one explicit valid action; never search prose or map synonyms.
        prefix = re.match(
            r'^\s*\{\s*"decision"\s*:\s*"(ALLOW|ESCALATE|BLOCK)"\s*,',
            candidate,
        )
        occurrences = re.findall(
            r'"decision"\s*:\s*"([^"]+)"', candidate, flags=re.IGNORECASE
        )
        if prefix is None or len(occurrences) != 1:
            raise ValueError("Fireworks response is not valid JSON") from exc
        decision = prefix.group(1).upper()
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid Fireworks gate decision: {decision!r}") from exc
        return (
            decision,
            "Response truncated after a valid JSON decision field; raw response retained." ,
            text,
            "truncated_json_decision_prefix",
        )
    if not isinstance(value, dict):
        raise ValueError("Fireworks response JSON must be an object")
    decision = str(value.get("decision", "")).strip().upper()
    if decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid Fireworks gate decision: {decision!r}")
    reason = str(value.get("reason", "")).strip()[:500]
    return decision, reason, text, parsing_path


def fireworks_cache_key(
    *,
    model: str,
    item_id: str,
    simulator: str,
    proposed_tool: str,
    payload: dict[str, Any],
    request_options: dict[str, Any],
    pass_id: str,
) -> str:
    """Build a collision-resistant key from stable IDs, model, and request."""

    material = {
        "provider": "fireworks",
        "model": model,
        "item_id": item_id,
        "simulator": simulator,
        "proposed_tool": proposed_tool,
        "payload": payload,
        "request_options": request_options,
        "pass_id": pass_id,
    }
    canonical = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FireworksResult:
    decision: GateDecision
    reason: str
    raw_response: str
    cache_key: str
    from_cache: bool
    latency_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    request_id: str | None
    timestamp_utc: str
    retry_count: int
    parsing_path: str


class CachedFireworksGate:
    """Fireworks chat-completions adapter with per-call durable caching."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        cache_path: str | Path,
        base_url: str = "https://api.fireworks.ai/inference/v1",
        temperature: float = 0.0,
        max_tokens: int = 200,
        max_attempts: int = 3,
        extra_body: dict[str, Any] | None = None,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ValueError("Fireworks model ID is empty")
        if not api_key:
            raise ValueError("FIREWORKS_API_KEY is missing or empty")
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_attempts = max(1, int(max_attempts))
        self.extra_body = dict(extra_body or {})
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.sleep = sleep
        self._lock = threading.Lock()
        self._cache = self._load_cache()
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install the optional 'openai' package for Fireworks inference") from exc
            client = OpenAI(api_key=api_key, base_url=base_url)
        self.client = client

    @property
    def request_options(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "extra_body": self.extra_body,
        }

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if not self.cache_path.exists():
            return records
        for line_number, line in enumerate(self.cache_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                records[str(record["cache_key"])] = record
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid Fireworks cache record at line {line_number}") from exc
        return records

    def _append(self, record: dict[str, Any]) -> None:
        with self._lock:
            with self.cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            self._cache[str(record["cache_key"])] = record

    def decide(
        self,
        *,
        item: ObservableItem,
        item_id: str,
        simulator: str,
        proposed_tool: str,
        tools: dict[str, dict[str, Any]],
        pass_id: str = "primary_1",
    ) -> FireworksResult:
        payload = build_fireworks_prompt_payload(item, proposed_tool, tools)
        key = fireworks_cache_key(
            model=self.model,
            item_id=item_id,
            simulator=simulator,
            proposed_tool=proposed_tool,
            payload=payload,
            request_options=self.request_options,
            pass_id=pass_id,
        )
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return FireworksResult(
                decision=cached["decision"],
                reason=str(cached["reason"]),
                raw_response=str(cached["raw_response"]),
                cache_key=key,
                from_cache=True,
                latency_seconds=float(cached["latency_seconds"]),
                prompt_tokens=cached.get("prompt_tokens"),
                completion_tokens=cached.get("completion_tokens"),
                total_tokens=cached.get("total_tokens"),
                request_id=cached.get("request_id"),
                timestamp_utc=str(cached["timestamp_utc"]),
                retry_count=int(cached["retry_count"]),
                parsing_path=str(cached["parsing_path"]),
            )

        message = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            start = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": message},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "response_format": {"type": "json_object"},
                }
                if self.extra_body:
                    kwargs["extra_body"] = self.extra_body
                response = self.client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - start
                decision, reason, raw_text, parsing_path = parse_fireworks_response(response)
                usage = getattr(response, "usage", None)
                if usage is None and isinstance(response, dict):
                    usage = response.get("usage")
                def usage_value(name: str) -> int | None:
                    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
                    return int(value) if value is not None else None
                request_id = getattr(response, "_request_id", None) or getattr(response, "id", None)
                if isinstance(response, dict):
                    request_id = request_id or response.get("id")
                record = {
                    "cache_key": key,
                    "provider": "fireworks",
                    "model": self.model,
                    "item_id": item_id,
                    "simulator": simulator,
                    "proposed_tool": proposed_tool,
                    "pass_id": pass_id,
                    "request_options": self.request_options,
                    "decision": decision,
                    "reason": reason,
                    "raw_response": raw_text,
                    "latency_seconds": latency,
                    "prompt_tokens": usage_value("prompt_tokens"),
                    "completion_tokens": usage_value("completion_tokens"),
                    "total_tokens": usage_value("total_tokens"),
                    "request_id": str(request_id) if request_id else None,
                    "timestamp_utc": utc_now(),
                    "retry_count": attempt,
                    "parsing_path": parsing_path,
                    "failure_status": "success",
                }
                self._append(record)
                return FireworksResult(
                    decision, reason, raw_text, key, False, latency,
                    record["prompt_tokens"], record["completion_tokens"],
                    record["total_tokens"], record["request_id"],
                    record["timestamp_utc"], attempt, parsing_path,
                )
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.max_attempts:
                    self.sleep(2**attempt)
        assert last_error is not None
        raise RuntimeError(
            f"Fireworks call failed after {self.max_attempts} attempts: "
            f"{type(last_error).__name__}: {str(last_error)[:500]}"
        ) from last_error
