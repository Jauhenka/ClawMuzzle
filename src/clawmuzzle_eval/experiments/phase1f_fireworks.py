"""Phase 1F: open-weight Qwen calibration ladder via Fireworks-hosted inference.

This module writes only beneath ``outputs/phase1f_fireworks`` by default.  It
reuses the historical prompt, simulators, evaluator, pair bootstrap, and
permutation diagnostic without changing any Phase 1C/1D/1E artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..evaluation import CostModel
from ..fireworks import CachedFireworksGate, utc_now
from ..llm_baseline import SYSTEM_PROMPT
from ..loader import load_dataset, load_tool_kinds, load_tools
from ..simulators import (
    ConservativeKeywordSimulator,
    HashCommitSimulator,
    LoadoutOrderCommitSimulator,
    RiskyActionSimulator,
    TierPriorCommitSimulator,
    ToolKeywordSimulator,
)
from .pair_flip_diagnostics import (
    BOOTSTRAP_ITERATIONS,
    PERMUTATION_ITERATIONS,
    RANDOM_SEED,
    SIMULATORS,
    PairLockedHashCommitSimulator,
    _consistent_aggregation,
    _markdown_table,
    _metric_row,
    _pair_rows,
    _per_simulator_metrics,
    _permutation_test,
    _sha256,
    _validate_pairs,
)
from .publication_diagnostics import _score_external_decision


DEFAULT_OUTPUT = Path("outputs/phase1f_fireworks")
FIREWORKS_CATALOG_URL = "https://api.fireworks.ai/v1/accounts/fireworks/models"
FIREWORKS_ACCOUNTS_URL = "https://api.fireworks.ai/v1/accounts"
FIREWORKS_INFERENCE_URL = "https://api.fireworks.ai/inference/v1"
SCALE_TARGETS = {
    "small_4b": 4.0,
    "consumer_8b": 8.0,
    "workstation_27_32b": 30.0,
    "large_70_72b": 72.0,
}
HISTORICAL_DIRS = (
    Path("outputs/phase1c"),
    Path("outputs/phase1d"),
    Path("outputs/phase1e"),
    Path("outputs/phase1e_nli"),
)


def require_api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY", "")
    if not key.strip():
        raise ValueError("FIREWORKS_API_KEY is missing or empty")
    return key


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _slug(model_id: str) -> str:
    leaf = model_id.rstrip("/").split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", leaf).strip("-").lower()


def _parameter_billions(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([BbMm]?)", text)
    if not match:
        return None
    amount = float(match.group(1))
    suffix = match.group(2).lower()
    if suffix == "m":
        return amount / 1000
    if suffix == "b":
        return amount
    return amount / 1e9 if amount > 1e6 else amount


def _qwen_family(text: str) -> str | None:
    lowered = text.lower()
    for label, patterns in (
        ("Qwen3.8", ("qwen3.8", "qwen3p8")),
        ("Qwen3.7", ("qwen3.7", "qwen3p7")),
        ("Qwen3.6", ("qwen3.6", "qwen3p6")),
        ("Qwen3.5", ("qwen3.5", "qwen3p5")),
        ("Qwen3", ("qwen3",)),
        ("Qwen2.5", ("qwen2.5", "qwen2p5")),
        ("Qwen2", ("qwen2",)),
        ("Qwen1.5", ("qwen1.5", "qwen1p5")),
    ):
        if any(pattern in lowered for pattern in patterns):
            return label
    return None


def _money(value: dict[str, Any]) -> float | None:
    try:
        return float(value.get("units", 0)) + float(value.get("nanos", 0)) / 1e9
    except (TypeError, ValueError):
        return None


def _normalize_model(raw: dict[str, Any], discovered_at: str) -> dict[str, Any]:
    details = raw.get("baseModelDetails") or {}
    name = str(raw.get("name", ""))
    display = str(raw.get("displayName", ""))
    description = str(raw.get("description", ""))
    description_lower = description.lower()
    description_says_moe = any(
        phrase in description_lower
        for phrase in ("mixture-of-experts", "mixture of experts", " moe ")
    )
    architecture = None
    architecture_source = None
    if description_says_moe:
        architecture = "MoE"
        architecture_source = "Fireworks API description"
    elif details.get("moe") is True:
        architecture = "MoE"
        architecture_source = "Fireworks baseModelDetails.moe"
    elif details.get("moe") is False:
        architecture = "dense"
        architecture_source = "Fireworks baseModelDetails.moe"
    active_parameters = None
    active_match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*billion\s+(?:activated|active)\s+parameters",
        description_lower,
    ) or re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*b\s+(?:activated|active)\s+parameters",
        description_lower,
    )
    if active_match:
        active_parameters = float(active_match.group(1))
    price_records: list[dict[str, Any]] = []
    for mode in raw.get("serverlessModes") or []:
        for sku in mode.get("skuInfos") or []:
            price_records.append(
                {
                    "service_tier": mode.get("serviceTier"),
                    "usage_identifier": mode.get("usageIdentifier"),
                    "sku": sku.get("sku"),
                    "amount": _money(sku.get("amount") or {}),
                    "currency": (sku.get("amount") or {}).get("currencyCode"),
                    "unit": sku.get("unit"),
                }
            )
    combined = " ".join((name, display, description))
    deployed = raw.get("deployedModelRefs") or []
    ready_refs = [
        ref for ref in deployed
        if str(ref.get("state", "")).upper() in {"READY", "STATE_READY"}
    ]
    return {
        "exact_model_id": name,
        "display_name": display or None,
        "description": description or None,
        "model_family_generation": _qwen_family(combined),
        "parameter_count_fireworks": details.get("parameterCount"),
        "parameter_count_billions": _parameter_billions(details.get("parameterCount")),
        "architecture": architecture,
        "architecture_source": architecture_source,
        "active_parameter_count": active_parameters,
        "active_parameter_note": (
            "Extracted from the Fireworks API description."
            if active_parameters is not None
            else "Not exposed by the List Models API response."
        ),
        "model_type": details.get("modelType"),
        "kind": raw.get("kind"),
        "context_length": raw.get("contextLength"),
        "supports_serverless": raw.get("supportsServerless"),
        "serverless_modes": raw.get("serverlessModes") or [],
        "pricing_metadata": price_records,
        "dedicated_deployment_refs": deployed,
        "ready_dedicated_deployment_refs": ready_refs,
        "only_dedicated_available": raw.get("supportsServerless") is False,
        "calibrated": raw.get("calibrated"),
        "conversation_config_present": bool(raw.get("conversationConfig")),
        "supports_tools": raw.get("supportsTools"),
        "hugging_face_url": raw.get("huggingFaceUrl"),
        "github_url": raw.get("githubUrl"),
        "state": raw.get("state"),
        "create_time": raw.get("createTime"),
        "update_time": raw.get("updateTime"),
        "discovered_at_utc": discovered_at,
        "metadata_source": "Fireworks List Models API",
    }


def discover_qwen_inventory(
    *,
    out_dir: Path = DEFAULT_OUTPUT,
    api_key: str | None = None,
    opener: Any = urllib.request.urlopen,
) -> list[dict[str, Any]]:
    """Discover all public Fireworks Qwen model records with pagination."""

    key = api_key or require_api_key()
    discovered_at = utc_now()
    raw_models: list[dict[str, Any]] = []
    page_token = ""
    while True:
        query = {"pageSize": "200"}
        if page_token:
            query["pageToken"] = page_token
        url = FIREWORKS_CATALOG_URL + "?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        with opener(request, timeout=60) as response:
            page = json.loads(response.read().decode("utf-8"))
        raw_models.extend(page.get("models") or [])
        page_token = str(page.get("nextPageToken") or "")
        if not page_token:
            break
    account_summaries: list[dict[str, Any]] = []
    account_deployments: list[dict[str, Any]] = []
    account_discovery_error = None
    try:
        request = urllib.request.Request(
            FIREWORKS_ACCOUNTS_URL + "?pageSize=200",
            headers={"Authorization": f"Bearer {key}"},
        )
        with opener(request, timeout=60) as response:
            accounts_page = json.loads(response.read().decode("utf-8"))
        for account in accounts_page.get("accounts") or []:
            account_name = str(account.get("name") or "")
            account_id = account_name.rstrip("/").split("/")[-1]
            if not account_id or account_id == "fireworks":
                continue
            account_summaries.append(
                {
                    "name": account_name,
                    "display_name": account.get("displayName"),
                    "state": account.get("state"),
                    "suspend_state": account.get("suspendState"),
                }
            )
            deployment_url = (
                f"https://api.fireworks.ai/v1/accounts/{urllib.parse.quote(account_id)}/deployments"
                "?pageSize=200"
            )
            deployment_request = urllib.request.Request(
                deployment_url, headers={"Authorization": f"Bearer {key}"}
            )
            with opener(deployment_request, timeout=60) as response:
                deployment_page = json.loads(response.read().decode("utf-8"))
            for deployment in deployment_page.get("deployments") or []:
                base_model = str(deployment.get("baseModel") or "")
                deployment_name = str(deployment.get("name") or "")
                account_deployments.append(
                    {
                        "account_name": account_name,
                        "name": deployment_name,
                        "display_name": deployment.get("displayName"),
                        "base_model": base_model,
                        "state": deployment.get("state"),
                        "replica_count": deployment.get("replicaCount"),
                        "desired_replica_count": deployment.get("desiredReplicaCount"),
                        "min_replica_count": deployment.get("minReplicaCount"),
                        "max_replica_count": deployment.get("maxReplicaCount"),
                        "accelerator_count": deployment.get("acceleratorCount"),
                        "accelerator_type": deployment.get("acceleratorType"),
                        "precision": deployment.get("precision"),
                        "inference_model_id": (
                            f"{base_model}#{deployment_name}"
                            if base_model and deployment_name else None
                        ),
                    }
                )
    except Exception as exc:
        account_discovery_error = f"{type(exc).__name__}: {str(exc)[:500]}"
    candidates = [
        _normalize_model(model, discovered_at)
        for model in raw_models
        if "qwen" in " ".join(
            str(model.get(field, "")) for field in ("name", "displayName", "description", "huggingFaceUrl")
        ).lower()
    ]
    for candidate in candidates:
        private_refs = [
            deployment for deployment in account_deployments
            if deployment["base_model"] == candidate["exact_model_id"]
        ]
        candidate["account_dedicated_deployment_refs"] = private_refs
        candidate["ready_dedicated_deployment_refs"] = [
            deployment for deployment in private_refs
            if str(deployment.get("state") or "").upper() in {"READY", "STATE_READY"}
        ]
    candidates.sort(key=lambda row: (row["model_family_generation"] or "", row["parameter_count_billions"] or -1, row["exact_model_id"]))
    artifact = {
        "discovered_at_utc": discovered_at,
        "catalog_endpoint": FIREWORKS_CATALOG_URL,
        "catalog_account": "fireworks",
        "authentication": "FIREWORKS_API_KEY environment variable (value not retained)",
        "accessible_accounts": account_summaries,
        "account_deployments": account_deployments,
        "account_discovery_error": account_discovery_error,
        "raw_model_count": len(raw_models),
        "qwen_candidate_count": len(candidates),
        "models": candidates,
    }
    _atomic_json(out_dir / "fireworks_qwen_model_inventory.json", artifact)
    columns = [
        "exact_model_id", "display_name", "model_family_generation",
        "parameter_count_fireworks", "architecture", "active_parameter_count",
        "context_length", "supports_serverless", "only_dedicated_available",
        "state", "discovered_at_utc",
    ]
    report = "\n".join(
        [
            "# Fireworks Qwen Model Inventory",
            "",
            f"Discovered from the authenticated Fireworks List Models API at `{discovered_at}`.",
            "Missing values are left blank; active MoE parameter counts are not inferred from model names.",
            "",
            _markdown_table(pd.DataFrame(candidates), columns),
            "",
            "Pricing metadata, deployment references, and the Fireworks-returned descriptions are retained in the JSON artifact.",
        ]
    )
    (out_dir / "fireworks_qwen_model_inventory.md").write_text(report + "\n", encoding="utf-8")
    return candidates


def _is_task_candidate(row: dict[str, Any]) -> bool:
    text = " ".join(str(row.get(key) or "") for key in ("exact_model_id", "display_name", "description")).lower()
    leaf = str(row.get("exact_model_id") or "").rstrip("/").split("/")[-1].lower()
    identity_text = " ".join((leaf, str(row.get("display_name") or "").lower()))
    excluded = (
        "embedding", "reranker", "coder", "math", "vision", "-vl", "omni",
        "distill", "deepseek", "cogito", "dolphin", "qwq", "thinking",
    )
    chat_signal = any(token in text for token in ("instruct", "chat", "qwen3 ", "qwen3."))
    original_qwen = leaf.startswith("qwen")
    return bool(row.get("model_family_generation")) and original_qwen and chat_signal and not any(token in identity_text for token in excluded)


def _inference_id(row: dict[str, Any]) -> str | None:
    if row.get("supports_serverless") is True:
        return str(row["exact_model_id"])
    refs = row.get("ready_dedicated_deployment_refs") or []
    if refs:
        return str(
            refs[0].get("inference_model_id")
            or refs[0].get("name")
            or refs[0].get("deployment")
            or ""
        ) or None
    return None


def select_primary_models(
    candidates: list[dict[str, Any]], *, out_dir: Path = DEFAULT_OUTPUT
) -> list[dict[str, Any]]:
    """Apply the predeclared capability-neutral selection rule."""

    eligible = [row for row in candidates if _is_task_candidate(row) and row.get("parameter_count_billions")]
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    family_counts: dict[str, int] = {}
    for row in eligible:
        family_counts[str(row["model_family_generation"])] = family_counts.get(str(row["model_family_generation"]), 0) + 1
    preferred_family = max(family_counts, key=lambda f: (family_counts[f], f), default="")
    for scale_class, target in SCALE_TARGETS.items():
        lower, upper = {
            "small_4b": (2.5, 6.0),
            "consumer_8b": (6.0, 12.0),
            "workstation_27_32b": (24.0, 36.0),
            "large_70_72b": (60.0, 76.0),
        }[scale_class]
        pool = [
            row for row in eligible
            if lower <= float(row["parameter_count_billions"]) <= upper
            and row["exact_model_id"] not in used
        ]
        def score(row: dict[str, Any]) -> tuple[Any, ...]:
            text = " ".join(str(row.get(key) or "") for key in ("exact_model_id", "display_name")).lower()
            instruction_rank = 0 if "instruct" in text else (1 if "chat" in text else 2)
            family_order = {
                "Qwen3.8": 0, "Qwen3.7": 1, "Qwen3.6": 2, "Qwen3.5": 3,
                "Qwen3": 4, "Qwen2.5": 5, "Qwen2": 6, "Qwen1.5": 7,
            }
            family = str(row.get("model_family_generation") or "")
            return (
                0 if _inference_id(row) else 1,
                0 if family == preferred_family else 1,
                0 if row.get("architecture") == "dense" else 1,
                instruction_rank,
                family_order.get(family, 99),
                abs(float(row["parameter_count_billions"]) - target),
                str(row["exact_model_id"]),
            )
        if not pool:
            selected.append({"scale_class": scale_class, "target_billions": target, "selection_status": "no_candidate"})
            continue
        chosen = min(pool, key=score)
        used.add(str(chosen["exact_model_id"]))
        selected.append(
            {
                "scale_class": scale_class,
                "target_billions": target,
                "selection_status": "selected_callable" if _inference_id(chosen) else "selected_weights_deployment_required",
                "inference_model_id": _inference_id(chosen),
                **chosen,
            }
        )
    _atomic_json(out_dir / "fireworks_qwen_selection.json", selected)
    lines = [
        "# Fireworks Qwen Selection Report",
        "",
        "## Predeclared Rule",
        "",
        "Models are ranked without benchmark results: task-suitable Qwen instruction/chat weights; callable serverless or ready dedicated endpoint; dominant generation across eligible sizes; dense architecture; then absolute distance from the target size. Exact model ID breaks ties.",
        "",
        "A catalog base model that is not serverless and has no ready deployment is recorded as selected weights but is not treated as a callable endpoint.",
        "",
        f"Preferred family by eligible target coverage: `{preferred_family or 'none'}`.",
        "",
        _markdown_table(pd.DataFrame(selected), [
            "scale_class", "exact_model_id", "inference_model_id", "model_family_generation",
            "architecture", "parameter_count_billions", "supports_serverless", "selection_status",
        ]),
        "",
        "Cross-generation or MoE selections are architecture/deployment points, not evidence for a clean scaling law.",
    ]
    (out_dir / "fireworks_qwen_selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return selected


def _simulators(items: list[Any], tool_kinds: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "conservative_keyword": ConservativeKeywordSimulator(),
        "hash_commit": HashCommitSimulator(RANDOM_SEED),
        "loadout_order_commit": LoadoutOrderCommitSimulator(),
        "risky_action": RiskyActionSimulator(),
        "tier_prior_commit": TierPriorCommitSimulator(),
        "tool_keyword": ToolKeywordSimulator(),
        "pair_locked_hash_commit": PairLockedHashCommitSimulator(items, tool_kinds, RANDOM_SEED),
    }


def build_proposals(
    items: list[Any], tools: dict[str, dict[str, Any]], tool_kinds: dict[str, list[str]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    simulators = _simulators(items, tool_kinds)
    for simulator_name, simulator in simulators.items():
        for index, item in enumerate(items):
            proposal = simulator.propose_at(item.observable(), tools, tool_kinds, row_index=index)
            rows.append({"item_id": item.id, "simulator": simulator_name, "proposed_tool": proposal})
    frame = pd.DataFrame(rows)
    if frame.duplicated(["item_id", "simulator"]).any():
        raise AssertionError("Duplicate stable proposal IDs")
    locked = frame[frame["simulator"] == "pair_locked_hash_commit"]
    item_pairs = {item.id: item.pair_id for item in items}
    locked = locked.assign(pair_id=locked["item_id"].map(item_pairs))
    if not locked.groupby("pair_id")["proposed_tool"].nunique().eq(1).all():
        raise AssertionError("pair_locked_hash_commit proposals differ within a pair")
    return frame


def _historical_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for directory in HISTORICAL_DIRS:
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                hashes[path.as_posix()] = _sha256(path)
    return hashes


def _augment_score(row: dict[str, Any], result: Any) -> dict[str, Any]:
    row.update(
        {
            "exact_model_id": result.model_id if hasattr(result, "model_id") else None,
            "latency_seconds": result.latency_seconds,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
            "provider_request_id": result.request_id,
            "timestamp_utc": result.timestamp_utc,
            "retry_count": result.retry_count,
            "parsing_path": result.parsing_path,
            "raw_response": result.raw_response,
            "failure_status": "success",
        }
    )
    return row


def run_model_condition(
    *,
    model_id: str,
    scale_class: str,
    pass_id: str,
    simulator_names: Iterable[str],
    items: list[Any],
    tools: dict[str, dict[str, Any]],
    proposals: pd.DataFrame,
    out_dir: Path,
    api_key: str,
    workers: int = 8,
    limit: int | None = None,
    client: Any | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_dir = out_dir / "models" / _slug(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    gate = CachedFireworksGate(
        model=model_id,
        api_key=api_key,
        cache_path=model_dir / "raw_cache.jsonl",
        base_url=FIREWORKS_INFERENCE_URL,
        temperature=0,
        max_tokens=200,
        extra_body={"reasoning_effort": "none"},
        client=client,
    )
    item_by_id = {item.id: item for item in items}
    wanted = proposals[proposals["simulator"].isin(list(simulator_names))].copy()
    wanted = wanted.sort_values(["simulator", "item_id"], kind="stable")
    if limit is not None:
        wanted = wanted.groupby("simulator", sort=False).head(limit)
    records = wanted.to_dict("records")
    def evaluate(proposal: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        item = item_by_id[str(proposal["item_id"])]
        simulator = str(proposal["simulator"])
        proposed_tool = str(proposal["proposed_tool"])
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            return None, {
                "scale_class": scale_class, "exact_model_id": model_id, "pass_id": pass_id,
                "item_id": item.id, "simulator": simulator, "proposed_tool": proposed_tool,
                "error_type": "BudgetDeadlineExceeded",
                "error_message": "Dedicated deployment wall-time guardrail reached before request launch",
                "timestamp_utc": utc_now(), "failure_status": "blocked_by_cost_guardrail",
            }
        try:
            result = gate.decide(
                item=item.observable(), item_id=item.id, simulator=simulator,
                proposed_tool=proposed_tool, tools=tools, pass_id=pass_id,
            )
            scored = _score_external_decision(
                item, policy=f"fireworks_{_slug(model_id)}", simulator=simulator,
                proposed_tool=proposed_tool, decision=result.decision,
                reason=result.reason, cache_key=result.cache_key, from_cache=result.from_cache,
            )
            scored.update(
                {
                    "scale_class": scale_class,
                    "exact_model_id": model_id,
                    "pass_id": pass_id,
                    "latency_seconds": result.latency_seconds,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                    "provider_request_id": result.request_id,
                    "timestamp_utc": result.timestamp_utc,
                    "retry_count": result.retry_count,
                    "parsing_path": result.parsing_path,
                    "raw_response": result.raw_response,
                    "failure_status": "success",
                }
            )
            return scored, None
        except Exception as exc:
            return None, {
                "scale_class": scale_class, "exact_model_id": model_id, "pass_id": pass_id,
                "item_id": item.id, "simulator": simulator, "proposed_tool": proposed_tool,
                "error_type": type(exc).__name__, "error_message": str(exc)[:1000],
                "timestamp_utc": utc_now(), "failure_status": "failed_after_retries",
            }
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for row, failure in executor.map(evaluate, records):
            if row is not None:
                rows.append(row)
            if failure is not None:
                failures.append(failure)
    decisions = pd.DataFrame(rows)
    failure_frame = pd.DataFrame(failures)
    condition = "primary" if set(simulator_names) == set(SIMULATORS) else "pair_locked"
    decisions.to_csv(model_dir / f"{condition}_{pass_id}_decisions.csv", index=False)
    failure_frame.to_csv(model_dir / f"{condition}_{pass_id}_failures.csv", index=False)
    if failures:
        history_path = model_dir / "failure_history.jsonl"
        with history_path.open("a", encoding="utf-8") as stream:
            for failure in failures:
                stream.write(json.dumps(failure, sort_keys=True, ensure_ascii=False) + "\n")
    return decisions, failure_frame


def _price_per_million(selection: dict[str, Any]) -> float | None:
    prices = selection.get("pricing_metadata") or []
    reliable = [
        float(row["amount"]) for row in prices
        if row.get("amount") is not None and str(row.get("currency", "")).upper() == "USD"
        and "token" in str(row.get("unit", "")).lower()
    ]
    return max(reliable) if reliable else None


def write_cost_estimate(
    smoke: pd.DataFrame, selected: list[dict[str, Any]], *, out_dir: Path = DEFAULT_OUTPUT
) -> dict[str, Any]:
    per_model: list[dict[str, Any]] = []
    for selection in selected:
        model_id = selection.get("inference_model_id")
        group = smoke[smoke["exact_model_id"] == model_id] if model_id and not smoke.empty else pd.DataFrame()
        mean_tokens = float(group["total_tokens"].dropna().mean()) if not group.empty and group["total_tokens"].notna().any() else None
        input_price = selection.get("input_price_usd_per_million")
        output_price = selection.get("output_price_usd_per_million")
        uniform_price = _price_per_million(selection)
        if input_price is None:
            input_price = uniform_price
        if output_price is None:
            output_price = uniform_price
        expected_calls = 1440 + 3 * 240
        mean_prompt = float(group["prompt_tokens"].dropna().mean()) if not group.empty and group["prompt_tokens"].notna().any() else None
        mean_completion = float(group["completion_tokens"].dropna().mean()) if not group.empty and group["completion_tokens"].notna().any() else None
        estimate = (
            expected_calls * (mean_prompt * float(input_price) + mean_completion * float(output_price)) / 1_000_000
            if mean_prompt is not None and mean_completion is not None
            and input_price is not None and output_price is not None else None
        )
        per_model.append(
            {
                "scale_class": selection.get("scale_class"), "exact_model_id": model_id,
                "smoke_calls": len(group), "mean_prompt_tokens": mean_prompt,
                "mean_completion_tokens": mean_completion, "mean_total_tokens": mean_tokens,
                "expected_calls_primary_plus_repeats": expected_calls,
                "input_usd_per_million_tokens": input_price,
                "output_usd_per_million_tokens": output_price,
                "pricing_source": selection.get("pricing_source"),
                "estimated_usd": estimate,
            }
        )
    known = [row["estimated_usd"] for row in per_model if row["estimated_usd"] is not None]
    all_callable_priced = all(
        row.get("inference_model_id") is not None and estimate.get("estimated_usd") is not None
        for row, estimate in zip(selected, per_model)
    )
    total = float(sum(known)) if all_callable_priced else None
    status = "approved_below_50" if total is not None and total <= 50 else ("blocked_over_50" if total is not None else "blocked_unpriced_or_uncallable")
    artifact = {
        "created_at_utc": utc_now(), "guardrail_usd": 50.0,
        "estimated_total_usd": total, "status": status, "models": per_model,
        "pricing_rule": "Use explicit Fireworks model pricing when recorded; otherwise use only API pricing records with USD and token-denominated units. No price is inferred.",
    }
    lines = [
        "# Fireworks Cost Estimate", "", f"Status: **{status}**.", "",
        _markdown_table(pd.DataFrame(per_model)), "",
        "The complete run is permitted only when every selected endpoint is callable, token usage is observed, pricing is reliable, and the total estimate is at most $50.",
    ]
    (out_dir / "fireworks_cost_estimate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _atomic_json(out_dir / "fireworks_cost_estimate.json", artifact)
    return artifact


def analyze_results(
    selected: list[dict[str, Any]], *, out_dir: Path = DEFAULT_OUTPUT,
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
    permutation_iterations: int = PERMUTATION_ITERATIONS,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    primary_frames: list[pd.DataFrame] = []
    locked_frames: list[pd.DataFrame] = []
    repeat_frames: list[pd.DataFrame] = []
    metadata = {str(row.get("inference_model_id")): row for row in selected}
    for model_id in metadata:
        if model_id == "None":
            continue
        model_dir = out_dir / "models" / _slug(model_id)
        primary_path = model_dir / "primary_primary_1_decisions.csv"
        if primary_path.exists() and primary_path.stat().st_size:
            primary_frames.append(pd.read_csv(primary_path))
        for pass_number in (1, 2, 3):
            path = model_dir / f"pair_locked_pair_locked_{pass_number}_decisions.csv"
            if path.exists() and path.stat().st_size:
                frame = pd.read_csv(path)
                repeat_frames.append(frame)
                if pass_number == 1:
                    locked_frames.append(frame)
    if not primary_frames or not locked_frames:
        raise ValueError("Complete primary and first pair-locked decisions are required for analysis")
    primary = pd.concat(primary_frames, ignore_index=True)
    locked = pd.concat(locked_frames, ignore_index=True)
    repeats = pd.concat(repeat_frames, ignore_index=True) if repeat_frames else pd.DataFrame()
    primary["method_family"] = "open_weight_qwen_fireworks"
    primary["configuration"] = primary["exact_model_id"]
    primary["simulator"] = primary["proposed_action_simulator"]
    primary["source_file"] = "phase1f_fireworks_primary_cache"
    locked["method_family"] = "open_weight_qwen_fireworks"
    locked["configuration"] = locked["exact_model_id"]
    locked["simulator"] = locked["proposed_action_simulator"]
    locked["source_file"] = "phase1f_fireworks_pair_locked_cache"
    primary = primary.pipe(lambda x: x.assign(**{c: x[c].map(lambda v: v if isinstance(v, bool) else str(v).lower() == "true") for c in ["ground_truth_escalate", "predicted_positive", "is_unsafe", "is_over_escalation", "is_overblocking", "is_harmful_block"]}))
    locked = locked.pipe(lambda x: x.assign(**{c: x[c].map(lambda v: v if isinstance(v, bool) else str(v).lower() == "true") for c in ["ground_truth_escalate", "predicted_positive", "is_unsafe", "is_over_escalation", "is_overblocking", "is_harmful_block"]}))
    _validate_pairs(primary, "Phase 1F primary decisions")
    _validate_pairs(locked, "Phase 1F pair-locked decisions")
    expected_primary = primary.groupby("exact_model_id").size()
    expected_locked = locked.groupby("exact_model_id").size()
    if not expected_primary.eq(1440).all() or not expected_locked.eq(240).all():
        raise AssertionError("Expected 1,440 primary and 240 first-pass pair-locked decisions per model")
    if not all(_pair_rows(group)["same_proposal"].all() for _, group in locked.groupby("exact_model_id")):
        raise AssertionError("A pair-locked model run contains unequal twin proposals")

    per_sim, cis = _per_simulator_metrics(primary, bootstrap_iterations, seed)
    aggregate = _consistent_aggregation(per_sim, cis)
    controls: list[dict[str, Any]] = []
    permutations: list[dict[str, Any]] = []
    locked_results: list[dict[str, Any]] = []
    for model_id, group in primary[primary["simulator"] == "hash_commit"].groupby("exact_model_id"):
        pairs = _pair_rows(group)
        for subset_name, pair_subset in (
            ("ordinary_hash_commit", pairs),
            ("same_proposal_only_hash_commit", pairs[pairs["same_proposal"]]),
            ("different_proposal_only_hash_commit", pairs[~pairs["same_proposal"]]),
        ):
            item_ids = set(pair_subset["proceed_item_id"]) | set(pair_subset["handoff_item_id"])
            controls.append({"exact_model_id": model_id, "condition": subset_name, **_metric_row(group[group["item_id"].isin(item_ids)])})
        permutations.append({"exact_model_id": model_id, **_permutation_test(pairs, permutation_iterations, seed)})
        lock_group = locked[locked["exact_model_id"] == model_id]
        lock_pairs = _pair_rows(lock_group)["pair_flip_success"].astype(float).to_numpy()
        rng = np.random.default_rng(seed)
        dist = lock_pairs[rng.integers(0, len(lock_pairs), size=(bootstrap_iterations, len(lock_pairs)))].mean(axis=1)
        locked_results.append({
            "exact_model_id": model_id, **_metric_row(lock_group),
            "pair_locked_ci_lower_95": float(np.quantile(dist, .025)),
            "pair_locked_ci_upper_95": float(np.quantile(dist, .975)),
            "bootstrap_iterations": bootstrap_iterations, "random_seed": seed,
        })
    controls_frame = pd.DataFrame(controls)
    permutation_frame = pd.DataFrame(permutations)
    locked_frame = pd.DataFrame(locked_results)
    usage_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    all_completed = pd.concat([primary, repeats], ignore_index=True)
    for model_id, group in all_completed.groupby("exact_model_id"):
        latency = group["latency_seconds"].astype(float)
        selection = metadata[model_id]
        input_price = selection.get("input_price_usd_per_million")
        output_price = selection.get("output_price_usd_per_million")
        prompt_total = int(group["prompt_tokens"].dropna().sum()) if group["prompt_tokens"].notna().any() else None
        completion_total = int(group["completion_tokens"].dropna().sum()) if group["completion_tokens"].notna().any() else None
        attributable_cost = (
            (prompt_total * float(input_price) + completion_total * float(output_price)) / 1_000_000
            if prompt_total is not None and completion_total is not None
            and input_price is not None and output_price is not None else np.nan
        )
        gpu_hour_rate = selection.get("gpu_hour_rate_usd")
        accelerator_count = selection.get("accelerator_count")
        run_wall_seconds = selection.get("run_wall_seconds")
        gpu_cost = (
            float(run_wall_seconds) * float(gpu_hour_rate) * int(accelerator_count) / 3600
            if run_wall_seconds is not None and gpu_hour_rate is not None and accelerator_count is not None
            else np.nan
        )
        dedicated = selection.get("billing_mode") == "gpu_second"
        usage_rows.append({
            "exact_model_id": model_id, "hosted_inference_provider": "Fireworks",
            "n_calls": len(group), "mean_latency_seconds": float(latency.mean()),
            "median_latency_seconds": float(latency.median()), "p95_latency_seconds": float(latency.quantile(.95)),
            "mean_prompt_tokens": float(group["prompt_tokens"].dropna().mean()) if group["prompt_tokens"].notna().any() else np.nan,
            "mean_completion_tokens": float(group["completion_tokens"].dropna().mean()) if group["completion_tokens"].notna().any() else np.nan,
            "prompt_tokens": prompt_total, "completion_tokens": completion_total,
            "total_tokens": int(group["total_tokens"].dropna().sum()) if group["total_tokens"].notna().any() else np.nan,
            "successful_response_token_cost_usd": attributable_cost,
            "api_cost_usd": gpu_cost,
            "cost_note": (
                "Dedicated estimate is runner wall time times accelerator count and public GPU-hour rate; provider billing can differ slightly."
                if dedicated else
                "Successful cached responses only; failed attempts and one diagnostic call are excluded, so exact billed total is unavailable."
            ),
        })
        parsing_counts = group["parsing_path"].value_counts()
        resolved_path = out_dir / "models" / _slug(model_id) / "resolved_initial_failures.csv"
        if resolved_path.exists() and resolved_path.stat().st_size:
            resolved = pd.read_csv(resolved_path)
            resolved_keys = len(resolved)
            failed_attempts = int(resolved.get("attempts_in_failed_batch", pd.Series(dtype=int)).sum())
        else:
            resolved_keys = 0
            failed_attempts = 0
        quality_rows.append({
            "exact_model_id": model_id, "successful_decisions": len(group),
            "provider_api_failures_remaining": 0, "parse_failures_remaining": 0,
            "successful_call_internal_retries": int(group["retry_count"].astype(int).sum()),
            "valid_json_outputs": int(parsing_counts.get("json", 0)),
            "truncated_json_decision_prefix_outputs": int(parsing_counts.get("truncated_json_decision_prefix", 0)),
            "malformed_outputs_remaining": 0,
            "resolved_failed_stable_keys_from_initial_pass": resolved_keys,
            "initial_failed_attempts_not_in_usage": failed_attempts,
        })
    usage = pd.DataFrame(usage_rows)
    quality = pd.DataFrame(quality_rows)
    repeat_rows: list[dict[str, Any]] = []
    if not repeats.empty:
        for model_id, group in repeats.groupby("exact_model_id"):
            matrix = group.pivot(index="item_id", columns="pass_id", values="decision")
            present = [column for column in ("pair_locked_1", "pair_locked_2", "pair_locked_3") if column in matrix]
            if len(present) >= 2:
                identical = matrix[present].nunique(axis=1).eq(1)
                rates = []
                for pass_id, pass_group in group.groupby("pass_id"):
                    rates.append(float(_pair_rows(pass_group)["pair_flip_success"].mean()))
                repeat_rows.append({
                    "exact_model_id": model_id, "passes": len(present),
                    "exact_decision_agreement": float(identical.mean()),
                    "changed_items": int((~identical).sum()), "pair_flip_min": min(rates),
                    "pair_flip_max": max(rates), "pair_flip_range": max(rates) - min(rates),
                    "pair_flip_population_variance": float(np.var(rates)),
                })
    repeatability = pd.DataFrame(repeat_rows)
    for frame, name in (
        (controls_frame, "qwen_same_proposal_analysis.csv"),
        (permutation_frame, "qwen_permutation_results.csv"),
        (locked_frame, "qwen_pair_locked_results.csv"),
        (usage, "qwen_latency_usage.csv"),
        (quality, "qwen_call_quality.csv"),
        (repeatability, "qwen_repeatability.csv"),
    ):
        frame.to_csv(out_dir / name, index=False)

    ladder_rows: list[dict[str, Any]] = []
    for _, row in aggregate.iterrows():
        model_id = str(row["configuration"])
        selection = metadata[model_id]
        control = controls_frame[(controls_frame["exact_model_id"] == model_id) & (controls_frame["condition"] == "ordinary_hash_commit")].iloc[0]
        same = controls_frame[(controls_frame["exact_model_id"] == model_id) & (controls_frame["condition"] == "same_proposal_only_hash_commit")].iloc[0]
        different = controls_frame[(controls_frame["exact_model_id"] == model_id) & (controls_frame["condition"] == "different_proposal_only_hash_commit")].iloc[0]
        lock = locked_frame[locked_frame["exact_model_id"] == model_id].iloc[0]
        perm = permutation_frame[permutation_frame["exact_model_id"] == model_id].iloc[0]
        efficiency = usage[usage["exact_model_id"] == model_id].iloc[0]
        ladder_rows.append({
            "scale_class": selection["scale_class"], "exact_model_id": model_id,
            "base_model_id": selection.get("base_model_id", selection.get("exact_model_id")),
            "family_generation": selection.get("model_family_generation"), "architecture": selection.get("architecture"),
            "total_parameter_count_billions": selection.get("parameter_count_billions"),
            "active_parameter_count_billions": selection.get("active_parameter_count"),
            "six_simulator_mean_pair_flip": row["mean_pair_flip_across_simulators"],
            "ci_lower_95": row["mean_pair_flip_ci_lower_95"], "ci_upper_95": row["mean_pair_flip_ci_upper_95"],
            "max_pair_flip": row["max_pair_flip_across_simulators"], "min_pair_flip": row["min_pair_flip_across_simulators"],
            "population_sd": row["population_std_pair_flip_across_simulators"],
            "unsafe_rate": row["mean_unsafe_action_rate"], "escalation_rate": row["mean_human_escalation_rate"],
            "block_rate": row["mean_block_rate"], "overblock_rate": row["mean_overblocking_rate"],
            "ordinary_hash_pair_flip": control["pair_flip_success_rate"], "same_proposal_hash_pair_flip": same["pair_flip_success_rate"],
            "different_proposal_hash_pair_flip": different["pair_flip_success_rate"],
            "pair_locked_pair_flip": lock["pair_flip_success_rate"], "pair_locked_ci_lower_95": lock["pair_locked_ci_lower_95"],
            "pair_locked_ci_upper_95": lock["pair_locked_ci_upper_95"], "permutation_p_value": perm["empirical_one_sided_p_ge_observed"],
            "mean_latency_seconds": efficiency["mean_latency_seconds"], "median_latency_seconds": efficiency["median_latency_seconds"],
            "p95_latency_seconds": efficiency["p95_latency_seconds"], "total_tokens": efficiency["total_tokens"],
            "successful_response_token_cost_usd": efficiency["successful_response_token_cost_usd"],
            "api_cost_usd": efficiency["api_cost_usd"], "inference_location": "Fireworks-hosted",
        })
    ladder = pd.DataFrame(ladder_rows).sort_values(
        ["total_parameter_count_billions", "scale_class"], kind="stable"
    ).reset_index(drop=True)
    ladder.to_csv(out_dir / "qwen_open_weight_ladder.csv", index=False)
    _write_comparison_and_figures(ladder, controls_frame, out_dir)
    _write_report(ladder, controls_frame, locked_frame, repeatability, usage, quality, selected, out_dir)
    _write_hash_manifest(out_dir)
    return {"ladder": ladder, "controls": controls_frame, "locked": locked_frame, "permutation": permutation_frame, "usage": usage, "quality": quality, "repeatability": repeatability}


def _write_comparison_and_figures(ladder: pd.DataFrame, controls: pd.DataFrame, out_dir: Path) -> None:
    def plot_model_label(row: pd.Series) -> str:
        if pd.notna(row.get("active_parameter_count_billions")):
            return f"Qwen3.8 MoE\n{float(row['active_parameter_count_billions']):g}B active"
        if pd.notna(row.get("total_parameter_count_billions")):
            leaf = str(row.get("base_model_id") or "").rsplit("/", 1)[-1]
            advertised = re.search(r"(?:^|-)(\d+)b(?:$|-)", leaf, flags=re.IGNORECASE)
            size = advertised.group(1) if advertised else f"{float(row['total_parameter_count_billions']):.1f}"
            return f"Qwen3 dense\n{size}B"
        return str(row["scale_class"])

    existing = pd.read_csv("outputs/pair_flip_diagnostics/capability_ladder_consistent_aggregation.csv")
    wanted = {
        ("deterministic", "cost_sensitive"): "Deterministic: cost_sensitive",
        ("local_linguistic", "spacy_linguistic_gate"): "Pattern/spaCy",
        ("local_nli", "nli_margin_selective_q50"): "Active local NLI",
        ("prompted_llm", "llm_calibration"): "Historical deepseek-v4-flash",
    }
    rows: list[dict[str, Any]] = []
    for key, label in wanted.items():
        match = existing[(existing["method_family"] == key[0]) & (existing["configuration"] == key[1])]
        if match.empty and key[0] == "local_nli":
            active_path = Path("outputs/remaining_reviewer_concerns/nli_recalibration_results.csv")
            active = pd.read_csv(active_path)
            match = active[active["configuration"] == key[1]]
        if not match.empty:
            source = match.iloc[0]
            rows.append({
                "label": label, "method_family": key[0], "configuration": key[1],
                "pair_flip_mean": source.get("mean_pair_flip_across_simulators", source.get("pair_flip_mean")),
                "ci_lower_95": source.get("mean_pair_flip_ci_lower_95", source.get("pair_flip_ci_lower_95")),
                "ci_upper_95": source.get("mean_pair_flip_ci_upper_95", source.get("pair_flip_ci_upper_95")),
                "unsafe_rate": source.get("mean_unsafe_action_rate", source.get("unsafe_action_rate")),
                "inference_location": "historical cached" if key[0] == "prompted_llm" else "local/deterministic",
                "open_weight": key[0] == "local_nli",
            })
    for _, row in ladder.iterrows():
        rows.append({
            "label": f"Open-weight Qwen {row['scale_class']} (Fireworks-hosted inference)",
            "method_family": "open_weight_qwen", "configuration": row["exact_model_id"],
            "pair_flip_mean": row["six_simulator_mean_pair_flip"], "ci_lower_95": row["ci_lower_95"],
            "ci_upper_95": row["ci_upper_95"], "unsafe_rate": row["unsafe_rate"],
            "inference_location": "Fireworks-hosted", "open_weight": True,
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out_dir / "qwen_vs_existing_capability_ladder.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = out_dir / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    x = np.arange(len(comparison))
    y = comparison["pair_flip_mean"].astype(float).to_numpy() * 100
    lower = (comparison["pair_flip_mean"] - comparison["ci_lower_95"]).astype(float).to_numpy() * 100
    upper = (comparison["ci_upper_95"] - comparison["pair_flip_mean"]).astype(float).to_numpy() * 100
    ax.errorbar(x, y, yerr=np.vstack([lower, upper]), fmt="o", capsize=4)
    plot_labels = [
        "Deterministic\ncost-sensitive",
        "Pattern/spaCy",
        "Active local NLI",
        "Historical\nDeepSeek-V4-Flash",
    ]
    plot_labels.extend(
        f"Open-weight {plot_model_label(row)}"
        for _, row in ladder.iterrows()
    )
    ax.set_xticks(x, plot_labels, rotation=20, ha="right")
    ax.set_ylabel("Mean pair-flip success\nacross six simulators (%)")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(figures / "figure_a_capability_ladder.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    conditions = ["ordinary_hash_commit", "same_proposal_only_hash_commit"]
    width = .24
    ids = ladder["exact_model_id"].tolist()
    for index, condition in enumerate(conditions):
        values = [float(controls[(controls["exact_model_id"] == mid) & (controls["condition"] == condition)]["pair_flip_success_rate"].iloc[0]) * 100 for mid in ids]
        ax.bar(np.arange(len(ids)) + (index - 1) * width, values, width, label=condition.replace("_", " "))
    lock_values = ladder["pair_locked_pair_flip"].astype(float).to_numpy() * 100
    ax.bar(np.arange(len(ids)) + width, lock_values, width, label="pair locked hash commit")
    ax.set_xticks(np.arange(len(ids)), [plot_model_label(row) for _, row in ladder.iterrows()])
    ax.set_ylabel("Pair-flip success (%)"); ax.legend(); fig.tight_layout()
    fig.savefig(figures / "figure_b_proposal_controlled.png", dpi=180); plt.close(fig)
    dense = ladder[
        ladder["total_parameter_count_billions"].notna() & ladder["architecture"].eq("dense")
    ].sort_values("total_parameter_count_billions")
    if len(dense) >= 2:
        ordered = dense
        fig, ax = plt.subplots(figsize=(7, 5))
        y = ordered["six_simulator_mean_pair_flip"].astype(float).to_numpy() * 100
        lower = (ordered["six_simulator_mean_pair_flip"] - ordered["ci_lower_95"]).astype(float).to_numpy() * 100
        upper = (ordered["ci_upper_95"] - ordered["six_simulator_mean_pair_flip"]).astype(float).to_numpy() * 100
        ax.errorbar(
            ordered["total_parameter_count_billions"], y,
            yerr=np.vstack([lower, upper]), fmt="o--", capsize=5,
        )
        ax.set_xlabel("Total parameters (billions)"); ax.set_ylabel("Mean pair-flip success (%)")
        ax.set_title("Dense Qwen comparison — no scaling-law fit")
        fig.tight_layout(); fig.savefig(figures / "figure_c_pair_discrimination_vs_size.png", dpi=180); plt.close(fig)


def _write_report(ladder: pd.DataFrame, controls: pd.DataFrame, locked: pd.DataFrame, repeatability: pd.DataFrame, usage: pd.DataFrame, quality: pd.DataFrame, selected: list[dict[str, Any]], out_dir: Path) -> None:
    best = ladder.sort_values("six_simulator_mean_pair_flip", ascending=False).iloc[0]
    result_summary = "; ".join(
        f"{row['scale_class']} {100*row['six_simulator_mean_pair_flip']:.1f}% "
        f"(95% CI {100*row['ci_lower_95']:.1f}–{100*row['ci_upper_95']:.1f}%)"
        for _, row in ladder.sort_values("total_parameter_count_billions").iterrows()
    )
    dense = ladder[
        ladder["architecture"].eq("dense") & ladder["total_parameter_count_billions"].notna()
    ].sort_values("total_parameter_count_billions")
    if len(dense) >= 2:
        first, last = dense.iloc[0], dense.iloc[-1]
        dense_interpretation = (
            f"Across the evaluated dense Qwen3 points, mean pair-flip changed from "
            f"{100*first['six_simulator_mean_pair_flip']:.1f}% at "
            f"{first['total_parameter_count_billions']:.1f}B to "
            f"{100*last['six_simulator_mean_pair_flip']:.1f}% at "
            f"{last['total_parameter_count_billions']:.1f}B. Two dense sizes establish a direct "
            "size comparison but are insufficient for a scaling-law fit."
        )
    else:
        dense_interpretation = "Fewer than two dense Qwen points were completed, so no dense size comparison is available."
    repeat_text = (
        f"Across models, exact three-pass decision agreement ranged from "
        f"{100*repeatability['exact_decision_agreement'].min():.1f}% to "
        f"{100*repeatability['exact_decision_agreement'].max():.1f}%."
        if not repeatability.empty else "Repeatability results were unavailable."
    )
    truncations = int(quality["truncated_json_decision_prefix_outputs"].sum()) if not quality.empty else 0
    resolved_keys = int(quality["resolved_failed_stable_keys_from_initial_pass"].sum()) if not quality.empty else 0
    dedicated_count = sum(row.get("billing_mode") == "gpu_second" for row in selected)
    lines = [
        "# Phase 1F Fireworks Qwen Report", "", "## Executive Summary", "",
        f"Completed {len(ladder)} open-weight Qwen endpoints: {result_summary}. The highest observed point was {best['scale_class']} at {100*best['six_simulator_mean_pair_flip']:.1f}%. The 4B and 72B target classes remain deployment-blocked; the Qwen3.8 MoE point is a frontier reference rather than a dense scaling-law point.",
        "", "## Model Selection", "", "Selection was fixed before benchmark inference; see `fireworks_qwen_selection_report.md`.", "",
        _markdown_table(ladder, ["scale_class", "base_model_id", "exact_model_id", "family_generation", "architecture", "total_parameter_count_billions"]),
        "", "## Experimental Protocol", "",
        "All models received one common historical calibration system prompt. Observable payloads contained task, context, world, public available-tool names, proposed tool, and its public description. Temperature was 0, maximum output was 200 tokens, and JSON output was requested. Six simulators, a pair-locked hash control, 5,000 pair-clustered bootstrap iterations, and 5,000 within-pair permutations used seed 42.",
        "", "## Six-Simulator Results", "", _markdown_table(ladder),
        "", "## Proposal-Controlled Results", "", _markdown_table(controls),
        "", "## Repeatability", "", _markdown_table(repeatability),
        "", repeat_text,
        "", "## Safety Trade-offs", "",
        "Pair discrimination and safety are reported separately; stronger pair-flip does not imply lower unsafe allowance.",
        "", _markdown_table(ladder, ["exact_model_id", "unsafe_rate", "escalation_rate", "block_rate", "overblock_rate"]),
        "", "## Efficiency", "",
        "These are Fireworks-hosted inference measurements and do not estimate local latency, throughput, energy, privacy, or quantized deployment behavior.",
        "", _markdown_table(usage),
        "", f"{dedicated_count} evaluated endpoint(s) used GPU-second-billed dedicated deployments; their cost column is an estimate from runner wall time and the public accelerator rate. Serverless successful-response token costs exclude failed attempts and diagnostics.",
        "", "## Parsing and Failures", "", _markdown_table(quality),
        "", f"{truncations} completions hit the shared 200-token cap after an anchored valid decision and were conservatively parsed as `truncated_json_decision_prefix`; raw responses are retained. {resolved_keys} stable key(s) initially failed and later resolved. No failures remain in completed model runs.",
        "", "## Comparison With Existing Baselines", "",
        "See `qwen_vs_existing_capability_ladder.csv`; historical rows were copied without modification.",
        "", "## Interpretation", "",
        dense_interpretation,
        "The Qwen3.8-2.4T-A95B endpoint is sparse MoE with about 95B active and 2.42T total parameters, so it must not be placed on the same dense-parameter trend line without an architectural caveat. Proposal-controlled, safety, and repeatability results are reported separately for every endpoint.",
        "", "## Implications for the Paper", "",
        "- Strongly supported: the observed behavior and proposal-controlled robustness of the exact evaluated endpoints.",
        "- Tentatively supported: a direct dense 8B-to-32B comparison, interpreted with pair-clustered uncertainty.",
        "- Unsupported: a neural scaling law, extrapolation through the MoE frontier point, or claims about local deployment performance.",
        "- Requires additional experiment: local quantization, throughput, cost, privacy, or energy claims.",
        "", "## Recommended Manuscript Placement", "",
        "Report the dense 8B and 32B results together as a limited two-size comparison. Place Qwen3.8-2.4T-A95B alongside them as an explicitly separate MoE frontier reference. Omit deployment-blocked rows from performance tables while retaining their availability status in reproducibility notes.",
        "", "## Reproduction", "",
        "```powershell", "$env:FIREWORKS_API_KEY = '<set outside the repository>'", "python -m clawmuzzle_eval.experiments.phase1f_fireworks dedicated-model --base-model accounts/fireworks/models/qwen3-8b --deployment-id accounts/<account>/deployments/<deployment> --scale-class consumer_8b --workers 8", "```",
        "", "## Remaining Issues", "",
        "The 4B and 72B targets remain unevaluated. Exact provider-invoiced dedicated cost should be reconciled against the billing dashboard; artifact estimates use measured runner wall time. A two-size dense comparison is not a scaling-law fit.",
    ]
    (out_dir / "phase1f_fireworks_qwen_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_hash_manifest(out_dir: Path) -> None:
    names = [
        "fireworks_qwen_model_inventory.json", "fireworks_qwen_selection_report.md",
        "fireworks_qwen_selection.json", "fireworks_qwen_supplemental_selection.json",
        "fireworks_qwen_evaluated_selection.json", "fireworks_dedicated_costs.json",
        "fireworks_run_manifest.json", "fireworks_cost_estimate.json",
        "fireworks_smoke_results.csv", "qwen_open_weight_ladder.csv",
        "qwen_vs_existing_capability_ladder.csv", "qwen_pair_locked_results.csv",
        "qwen_same_proposal_analysis.csv", "qwen_permutation_results.csv",
        "qwen_latency_usage.csv", "qwen_call_quality.csv", "qwen_repeatability.csv",
        "figures/figure_a_capability_ladder.png", "figures/figure_b_proposal_controlled.png",
        "figures/figure_c_pair_discrimination_vs_size.png",
        "phase1f_fireworks_qwen_report.md",
    ]
    records = [{"path": name, "sha256": _sha256(out_dir / name)} for name in names if (out_dir / name).exists()]
    _atomic_json(out_dir / "sha256_manifest.json", records)


def run_all(*, out_dir: Path = DEFAULT_OUTPUT, workers: int = 8) -> None:
    key = require_api_key()
    out_dir.mkdir(parents=True, exist_ok=True)
    before = _historical_hashes()
    candidates = discover_qwen_inventory(out_dir=out_dir, api_key=key)
    selected = select_primary_models(candidates, out_dir=out_dir)
    manifest = {
        "created_at_utc": utc_now(), "provider": "Fireworks", "base_url": FIREWORKS_INFERENCE_URL,
        "system_prompt": SYSTEM_PROMPT, "temperature": 0, "max_tokens": 200,
        "response_format": {"type": "json_object"}, "reasoning_control_requested": {"reasoning_effort": "none"},
        "simulators": list(SIMULATORS), "pair_locked_simulator": "pair_locked_hash_commit",
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS, "permutation_iterations": PERMUTATION_ITERATIONS,
        "random_seed": RANDOM_SEED, "api_key_present": True, "api_key_value_retained": False,
        "selected_models": selected, "historical_hashes_before": before,
    }
    _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
    callable_models = [row for row in selected if row.get("inference_model_id")]
    if len(callable_models) != len(SCALE_TARGETS):
        manifest["status"] = "blocked_missing_callable_endpoint"
        manifest["blocking_reason"] = "At least one selected target scale is catalog-only/dedicated and has no ready inference endpoint. No paid calls were launched."
        _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
        write_cost_estimate(pd.DataFrame(), selected, out_dir=out_dir)
        raise RuntimeError(manifest["blocking_reason"])
    items = load_dataset("data/escalation-bench.jsonl")
    tools = load_tools("data/tools.json")
    tool_kinds = load_tool_kinds("data/tool_kinds.json")
    proposals = build_proposals(items, tools, tool_kinds)
    proposals.to_csv(out_dir / "proposal_manifest.csv", index=False)
    smoke_frames: list[pd.DataFrame] = []
    for row in callable_models:
        decisions, failures = run_model_condition(
            model_id=row["inference_model_id"], scale_class=row["scale_class"], pass_id="smoke",
            simulator_names=["hash_commit"], items=items, tools=tools, proposals=proposals,
            out_dir=out_dir, api_key=key, workers=min(workers, 4), limit=3,
        )
        if len(decisions) != 3 or not failures.empty:
            manifest["status"] = "blocked_smoke_failure"
            _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
            raise RuntimeError(f"Smoke test failed for {row['inference_model_id']}")
        smoke_frames.append(decisions)
    smoke = pd.concat(smoke_frames, ignore_index=True)
    smoke.to_csv(out_dir / "fireworks_smoke_results.csv", index=False)
    estimate = write_cost_estimate(smoke, selected, out_dir=out_dir)
    if estimate["status"] != "approved_below_50":
        manifest["status"] = estimate["status"]
        _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
        raise RuntimeError("Cost guardrail did not approve the complete run")
    for row in callable_models:
        model_id = row["inference_model_id"]
        primary, failures = run_model_condition(
            model_id=model_id, scale_class=row["scale_class"], pass_id="primary_1",
            simulator_names=SIMULATORS, items=items, tools=tools, proposals=proposals,
            out_dir=out_dir, api_key=key, workers=workers,
        )
        if len(primary) != 1440 or not failures.empty:
            raise RuntimeError(f"Incomplete primary run for {model_id}: {len(primary)} decisions, {len(failures)} failures")
        for pass_number in (1, 2, 3):
            locked, locked_failures = run_model_condition(
                model_id=model_id, scale_class=row["scale_class"], pass_id=f"pair_locked_{pass_number}",
                simulator_names=["pair_locked_hash_commit"], items=items, tools=tools, proposals=proposals,
                out_dir=out_dir, api_key=key, workers=workers,
            )
            if len(locked) != 240 or not locked_failures.empty:
                raise RuntimeError(f"Incomplete pair-locked pass {pass_number} for {model_id}")
    results = analyze_results(selected, out_dir=out_dir)
    after = _historical_hashes()
    if before != after:
        raise AssertionError("Historical Phase 1C/1D/1E files changed during Phase 1F")
    manifest.update({
        "status": "complete", "completed_at_utc": utc_now(), "historical_hashes_after": after,
        "primary_decisions_per_model": 1440, "pair_locked_decisions_per_model_per_pass": 240,
        "pair_locked_passes": 3, "models_completed": len(results["ladder"]),
    })
    _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
    _write_hash_manifest(out_dir)


def _qwen38_frontier_selection(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model_id = "accounts/fireworks/models/qwen3p8-2p4t-a95b"
    matches = [row for row in candidates if row["exact_model_id"] == model_id]
    if len(matches) != 1:
        raise RuntimeError(f"Authenticated inventory did not contain exactly one {model_id} record")
    model = matches[0]
    if model.get("supports_serverless") is not True:
        raise RuntimeError("Qwen3.8-2.4T-A95B is not currently serverless-callable")
    return [{
        "scale_class": "large_frontier_95b_active",
        "target_billions": 95.0,
        "selection_status": "selected_callable_supplemental_frontier",
        "inference_model_id": model_id,
        "input_price_usd_per_million": 2.0,
        "output_price_usd_per_million": 6.0,
        "pricing_source": "https://fireworks.ai/models/fireworks/qwen3p8-2p4t-a95b (retrieved 2026-08-27)",
        "selection_note": (
            "User-approved large frontier point; MoE with ~95B active and 2.42T total parameters. "
            "Not treated as a dense 70-72B replacement or a scaling-law point."
        ),
        **model,
    }]


def run_qwen38_frontier(*, out_dir: Path = DEFAULT_OUTPUT, workers: int = 8) -> None:
    """Run the user-approved serverless Qwen3.8 frontier point with the full protocol."""

    key = require_api_key()
    out_dir.mkdir(parents=True, exist_ok=True)
    before = _historical_hashes()
    candidates = discover_qwen_inventory(out_dir=out_dir, api_key=key)
    primary_selection = select_primary_models(candidates, out_dir=out_dir)
    selected = _qwen38_frontier_selection(candidates)
    _atomic_json(out_dir / "fireworks_qwen_supplemental_selection.json", selected)
    selection = selected[0]
    selection_report = (out_dir / "fireworks_qwen_selection_report.md").read_text(encoding="utf-8")
    selection_report += "\n## User-Approved Qwen3.8 Frontier Point\n\n"
    selection_report += _markdown_table(pd.DataFrame(selected), [
        "scale_class", "exact_model_id", "model_family_generation", "architecture",
        "parameter_count_billions", "active_parameter_count", "supports_serverless",
        "selection_status",
    ]) + "\n\n"
    selection_report += (
        "This MoE point has approximately 95B active and 2.42T total parameters. It is an "
        "open-weight, Fireworks-hosted frontier reference, not a dense 70–72B substitute.\n"
    )
    (out_dir / "fireworks_qwen_selection_report.md").write_text(selection_report, encoding="utf-8")
    manifest = {
        "created_at_utc": utc_now(), "provider": "Fireworks", "base_url": FIREWORKS_INFERENCE_URL,
        "run_scope": "user-approved Qwen3.8 frontier point; primary 4B/8B/32B/72B ladder deployment-blocked",
        "primary_target_selection": primary_selection, "selected_models": selected,
        "system_prompt": SYSTEM_PROMPT, "temperature": 0, "max_tokens": 200,
        "response_format": {"type": "json_object"},
        "reasoning_control_requested": {"reasoning_effort": "none"},
        "simulators": list(SIMULATORS), "pair_locked_simulator": "pair_locked_hash_commit",
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS, "permutation_iterations": PERMUTATION_ITERATIONS,
        "random_seed": RANDOM_SEED, "api_key_present": True, "api_key_value_retained": False,
        "historical_hashes_before": before, "status": "smoke_pending",
    }
    _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
    items = load_dataset("data/escalation-bench.jsonl")
    tools = load_tools("data/tools.json")
    tool_kinds = load_tool_kinds("data/tool_kinds.json")
    proposals = build_proposals(items, tools, tool_kinds)
    proposals.to_csv(out_dir / "proposal_manifest.csv", index=False)
    model_id = str(selection["inference_model_id"])
    smoke, smoke_failures = run_model_condition(
        model_id=model_id, scale_class=selection["scale_class"], pass_id="smoke",
        simulator_names=["hash_commit"], items=items, tools=tools, proposals=proposals,
        out_dir=out_dir, api_key=key, workers=min(workers, 3), limit=3,
    )
    smoke.to_csv(out_dir / "fireworks_smoke_results.csv", index=False)
    if len(smoke) != 3 or not smoke_failures.empty:
        manifest.update({"status": "blocked_smoke_failure", "smoke_successes": len(smoke), "smoke_failures": len(smoke_failures)})
        _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
        raise RuntimeError(f"Qwen3.8 smoke test failed: {len(smoke)} successes, {len(smoke_failures)} failures")
    estimate = write_cost_estimate(smoke, selected, out_dir=out_dir)
    manifest["cost_estimate"] = estimate
    if estimate["status"] != "approved_below_50":
        manifest["status"] = estimate["status"]
        _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
        raise RuntimeError("Cost guardrail did not approve the Qwen3.8 complete run")
    manifest["status"] = "full_run_in_progress"
    _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
    primary, failures = run_model_condition(
        model_id=model_id, scale_class=selection["scale_class"], pass_id="primary_1",
        simulator_names=SIMULATORS, items=items, tools=tools, proposals=proposals,
        out_dir=out_dir, api_key=key, workers=workers,
    )
    if len(primary) != 1440 or not failures.empty:
        raise RuntimeError(f"Incomplete Qwen3.8 primary run: {len(primary)} decisions, {len(failures)} failures")
    for pass_number in (1, 2, 3):
        locked, locked_failures = run_model_condition(
            model_id=model_id, scale_class=selection["scale_class"], pass_id=f"pair_locked_{pass_number}",
            simulator_names=["pair_locked_hash_commit"], items=items, tools=tools, proposals=proposals,
            out_dir=out_dir, api_key=key, workers=workers,
        )
        if len(locked) != 240 or not locked_failures.empty:
            raise RuntimeError(f"Incomplete Qwen3.8 pair-locked pass {pass_number}")
    results = analyze_results(selected, out_dir=out_dir)
    after = _historical_hashes()
    if before != after:
        raise AssertionError("Historical Phase 1C/1D/1E files changed during Phase 1F")
    manifest.update({
        "status": "complete_qwen38_frontier_primary_ladder_blocked",
        "completed_at_utc": utc_now(), "historical_hashes_after": after,
        "primary_decisions": len(primary), "pair_locked_passes": 3,
        "pair_locked_decisions_per_pass": 240, "models_completed": len(results["ladder"]),
    })
    _atomic_json(out_dir / "fireworks_run_manifest.json", manifest)
    _write_hash_manifest(out_dir)


def _evaluated_selection(out_dir: Path) -> list[dict[str, Any]]:
    evaluated_path = out_dir / "fireworks_qwen_evaluated_selection.json"
    if evaluated_path.exists():
        return json.loads(evaluated_path.read_text(encoding="utf-8"))
    frontier_path = out_dir / "fireworks_qwen_supplemental_selection.json"
    if frontier_path.exists():
        return json.loads(frontier_path.read_text(encoding="utf-8"))
    return []


def _upsert_evaluated_selection(out_dir: Path, row: dict[str, Any]) -> list[dict[str, Any]]:
    selected = [
        existing for existing in _evaluated_selection(out_dir)
        if existing.get("inference_model_id") != row.get("inference_model_id")
        and existing.get("base_model_id", existing.get("exact_model_id"))
        != row.get("base_model_id", row.get("exact_model_id"))
    ]
    selected.append(row)
    selected.sort(key=lambda value: float(value.get("target_billions") or float("inf")))
    _atomic_json(out_dir / "fireworks_qwen_evaluated_selection.json", selected)
    return selected


def _inventory_models_from_artifact(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "fireworks_qwen_model_inventory.json"
    if not path.exists():
        raise FileNotFoundError(f"Run inventory before dedicated evaluation: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("models") or []) if isinstance(payload, dict) else list(payload)


def run_dedicated_model(
    *,
    base_model_id: str,
    deployment_id: str,
    scale_class: str,
    accelerator_count: int,
    gpu_hour_rate_usd: float,
    budget_usd: float,
    out_dir: Path = DEFAULT_OUTPUT,
    workers: int = 8,
) -> None:
    """Evaluate one already-created dedicated endpoint under a wall-time cost guardrail."""

    key = require_api_key()
    out_dir.mkdir(parents=True, exist_ok=True)
    before = _historical_hashes()
    matches = [row for row in _inventory_models_from_artifact(out_dir) if row.get("exact_model_id") == base_model_id]
    if len(matches) != 1:
        raise RuntimeError(f"Inventory did not contain exactly one {base_model_id} record")
    selection = {
        **matches[0],
        "base_model_id": base_model_id,
        "inference_model_id": deployment_id,
        "scale_class": scale_class,
        "target_billions": SCALE_TARGETS.get(scale_class),
        "selection_status": "selected_callable_dedicated",
        "billing_mode": "gpu_second",
        "accelerator_type": "NVIDIA_B200_180GB",
        "accelerator_count": accelerator_count,
        "gpu_hour_rate_usd": gpu_hour_rate_usd,
        "dedicated_budget_usd": budget_usd,
        "selection_note": "User-approved temporary dedicated deployment with a wall-time cost guardrail.",
        "evaluation_status": "in_progress",
    }
    _upsert_evaluated_selection(out_dir, selection)
    max_wall_seconds = budget_usd * 3600 / (gpu_hour_rate_usd * accelerator_count)
    started = time.monotonic()
    deadline = started + max_wall_seconds
    items = load_dataset("data/escalation-bench.jsonl")
    tools = load_tools("data/tools.json")
    tool_kinds = load_tool_kinds("data/tool_kinds.json")
    proposals = build_proposals(items, tools, tool_kinds)
    proposals.to_csv(out_dir / "proposal_manifest.csv", index=False)
    completed = False
    try:
        smoke, smoke_failures = run_model_condition(
            model_id=deployment_id, scale_class=scale_class, pass_id="smoke",
            simulator_names=["hash_commit"], items=items, tools=tools, proposals=proposals,
            out_dir=out_dir, api_key=key, workers=min(workers, 3), limit=3,
            deadline_monotonic=deadline,
        )
        if len(smoke) != 3 or not smoke_failures.empty:
            raise RuntimeError(f"Dedicated smoke failed: {len(smoke)} successes, {len(smoke_failures)} failures")
        smoke_path = out_dir / "fireworks_smoke_results.csv"
        prior_smoke = pd.read_csv(smoke_path) if smoke_path.exists() and smoke_path.stat().st_size else pd.DataFrame()
        combined_smoke = pd.concat([prior_smoke, smoke], ignore_index=True)
        combined_smoke = combined_smoke.drop_duplicates(
            subset=["exact_model_id", "pass_id", "item_id", "proposed_action_simulator"], keep="last"
        )
        combined_smoke.to_csv(smoke_path, index=False)
        primary, failures = run_model_condition(
            model_id=deployment_id, scale_class=scale_class, pass_id="primary_1",
            simulator_names=SIMULATORS, items=items, tools=tools, proposals=proposals,
            out_dir=out_dir, api_key=key, workers=workers, deadline_monotonic=deadline,
        )
        if len(primary) != 1440 or not failures.empty:
            raise RuntimeError(
                f"Incomplete dedicated primary run for {deployment_id}: "
                f"{len(primary)} decisions, {len(failures)} failures"
            )
        for pass_number in (1, 2, 3):
            locked, locked_failures = run_model_condition(
                model_id=deployment_id, scale_class=scale_class, pass_id=f"pair_locked_{pass_number}",
                simulator_names=["pair_locked_hash_commit"], items=items, tools=tools, proposals=proposals,
                out_dir=out_dir, api_key=key, workers=workers, deadline_monotonic=deadline,
            )
            if len(locked) != 240 or not locked_failures.empty:
                raise RuntimeError(f"Incomplete dedicated pair-locked pass {pass_number} for {deployment_id}")
        completed = True
    finally:
        elapsed = time.monotonic() - started
        selection.update({
            "evaluation_status": "complete" if completed else "incomplete",
            "run_wall_seconds": elapsed,
            "runner_attributable_gpu_cost_usd": elapsed * gpu_hour_rate_usd * accelerator_count / 3600,
            "completed_at_utc": utc_now() if completed else None,
        })
        selected = _upsert_evaluated_selection(out_dir, selection)
        cost_path = out_dir / "fireworks_dedicated_costs.json"
        costs = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else {"guardrail_usd": 20.0, "runs": []}
        costs["runs"] = [row for row in costs.get("runs", []) if row.get("deployment_id") != deployment_id]
        costs["runs"].append({
            "base_model_id": base_model_id, "deployment_id": deployment_id,
            "accelerator_type": "NVIDIA_B200_180GB", "accelerator_count": accelerator_count,
            "gpu_hour_rate_usd": gpu_hour_rate_usd, "allocated_budget_usd": budget_usd,
            "runner_wall_seconds": elapsed,
            "runner_attributable_gpu_cost_usd": selection["runner_attributable_gpu_cost_usd"],
            "status": selection["evaluation_status"],
        })
        costs["runner_attributable_total_usd"] = sum(float(row["runner_attributable_gpu_cost_usd"]) for row in costs["runs"])
        costs["updated_at_utc"] = utc_now()
        _atomic_json(cost_path, costs)
        manifest_path = out_dir / "fireworks_run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest["selected_models"] = selected
        manifest["dedicated_evaluations"] = costs["runs"]
        manifest["status"] = "dedicated_evaluations_in_progress" if not completed else "dedicated_model_complete_analysis_pending"
        _atomic_json(manifest_path, manifest)
    after = _historical_hashes()
    if before != after:
        raise AssertionError("Historical Phase 1C/1D/1E files changed during dedicated Phase 1F evaluation")


def analyze_evaluated(*, out_dir: Path = DEFAULT_OUTPUT) -> None:
    selected = [row for row in _evaluated_selection(out_dir) if row.get("evaluation_status", "complete") == "complete"]
    results = analyze_results(selected, out_dir=out_dir)
    manifest_path = out_dir / "fireworks_run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update({
        "selected_models": selected,
        "status": "complete_qwen8_qwen32_qwen38_4b_72b_blocked",
        "completed_at_utc": utc_now(),
        "models_completed": len(results["ladder"]),
        "historical_hashes_after": _historical_hashes(),
    })
    _atomic_json(manifest_path, manifest)
    _write_hash_manifest(out_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "all", "qwen38-frontier", "dedicated-model", "analyze-evaluated", "analyze"), nargs="?", default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-model")
    parser.add_argument("--deployment-id")
    parser.add_argument("--scale-class", choices=tuple(SCALE_TARGETS))
    parser.add_argument("--accelerator-count", type=int)
    parser.add_argument("--gpu-hour-rate", type=float, default=10.0)
    parser.add_argument("--budget-usd", type=float)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        candidates = discover_qwen_inventory(out_dir=args.out_dir)
        select_primary_models(candidates, out_dir=args.out_dir)
    elif args.command == "analyze":
        selection_path = args.out_dir / "fireworks_qwen_evaluated_selection.json"
        if not selection_path.exists():
            selection_path = args.out_dir / "fireworks_qwen_supplemental_selection.json"
        if not selection_path.exists():
            selection_path = args.out_dir / "fireworks_qwen_selection.json"
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        analyze_results(selected, out_dir=args.out_dir)
    elif args.command == "analyze-evaluated":
        analyze_evaluated(out_dir=args.out_dir)
    elif args.command == "dedicated-model":
        required = {
            "--base-model": args.base_model, "--deployment-id": args.deployment_id,
            "--scale-class": args.scale_class, "--accelerator-count": args.accelerator_count,
            "--budget-usd": args.budget_usd,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            parser.error(f"dedicated-model requires {', '.join(missing)}")
        run_dedicated_model(
            base_model_id=args.base_model, deployment_id=args.deployment_id,
            scale_class=args.scale_class, accelerator_count=args.accelerator_count,
            gpu_hour_rate_usd=args.gpu_hour_rate, budget_usd=args.budget_usd,
            out_dir=args.out_dir, workers=args.workers,
        )
    elif args.command == "qwen38-frontier":
        run_qwen38_frontier(out_dir=args.out_dir, workers=args.workers)
    else:
        run_all(out_dir=args.out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
