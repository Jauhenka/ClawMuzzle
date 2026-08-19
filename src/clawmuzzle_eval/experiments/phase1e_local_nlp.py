"""Phase 1E: local NLP calibration baselines between rules and prompted LLMs."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clawmuzzle-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..evaluation import CostModel, compute_metrics
from ..loader import load_dataset, load_tool_kinds, load_tools
from ..local_nlp import (
    HIDDEN_EVALUATOR_FIELDS,
    NLI_HYPOTHESES,
    CachedNLIScorer,
    EmbeddingPrototypeScorer,
    SpacyLinguisticGate,
    action_aware_target,
    aggregate_nli_scores,
    build_local_observable_payload,
    build_nli_premise,
    group_kfold_splits,
    observable_text,
    threshold_decision,
)
from ..models import EscalationItem
from ..simulators import (
    ConservativeKeywordSimulator,
    HashCommitSimulator,
    LoadoutOrderCommitSimulator,
    RiskyActionSimulator,
    TierPriorCommitSimulator,
    ToolKeywordSimulator,
    tool_tier,
)
from .publication_diagnostics import (
    METRIC_COLUMNS,
    _add_pair_rates,
    _markdown_table,
    _pair_taxonomy,
    _parse_bool,
    _score_external_decision,
)


DEFAULT_SIMULATORS = (
    "conservative_keyword", "tool_keyword", "risky_action", "hash_commit",
    "loadout_order_commit", "tier_prior_commit",
)
DETERMINISTIC_LADDER = {
    "always_escalate", "tool_criticality", "block_critical_harm",
    "clawmuzzle_tiered_final", "cost_sensitive",
}
DECISION_COLUMNS = [
    "item_id", "row_index", "simulator", "baseline_name", "decision", "reason",
    "proposed_tool", "risk_like_score", "uncertainty_like_score", "block_score",
    "escalate_score", "allow_score", "runtime_ms", "model_name", "cache_hit",
]
METRIC_OUTPUT_COLUMNS = [
    "baseline_name", "simulator", *[name for name in METRIC_COLUMNS if name not in {"tp", "fp", "fn", "tn"}],
    "FPR", "FNR", "TP", "FP", "FN", "TN",
    "mean_runtime_ms",
]


def _simulator_factories(seed: int) -> dict[str, Any]:
    return {
        "conservative_keyword": ConservativeKeywordSimulator,
        "tool_keyword": ToolKeywordSimulator,
        "risky_action": RiskyActionSimulator,
        "hash_commit": lambda: HashCommitSimulator(seed),
        "loadout_order_commit": LoadoutOrderCommitSimulator,
        "tier_prior_commit": TierPriorCommitSimulator,
    }


def _phase1d_path(path: str | Path) -> Path:
    requested = Path(path)
    if requested.exists():
        return requested
    alternate = requested.parent / "publication_diagnostics"
    if alternate.exists():
        return alternate
    return requested


def _proposal_frame(
    items: list[EscalationItem], tools: dict[str, dict[str, Any]],
    tool_kinds: dict[str, list[str]], phase1d_dir: Path, simulators: list[str],
    seed: int, limit: int | None,
) -> pd.DataFrame:
    item_order = {item.id: index for index, item in enumerate(items)}
    candidate = phase1d_dir / "disjoint_simulator_decisions.csv"
    if candidate.exists():
        frame = pd.read_csv(candidate)[
            ["item_id", "proposed_action_simulator", "proposed_commit_tool"]
        ].drop_duplicates()
        frame = frame.rename(columns={
            "proposed_action_simulator": "simulator", "proposed_commit_tool": "proposed_tool"
        })
        frame = frame[frame["simulator"].isin(simulators)].copy()
        frame["row_index"] = frame["item_id"].map(item_order)
    else:
        rows: list[dict[str, Any]] = []
        factories = _simulator_factories(seed)
        unknown = sorted(set(simulators) - factories.keys())
        if unknown:
            raise ValueError(f"Unknown simulators: {', '.join(unknown)}")
        for simulator_name in simulators:
            simulator = factories[simulator_name]()
            for index, item in enumerate(items):
                proposed = simulator.propose_at(
                    item.observable(), tools, tool_kinds, row_index=index
                )
                rows.append({
                    "item_id": item.id, "simulator": simulator_name,
                    "proposed_tool": proposed, "row_index": index,
                })
        frame = pd.DataFrame(rows)
    frame = frame.dropna(subset=["row_index"]).copy()
    frame["row_index"] = frame["row_index"].astype(int)
    if limit is not None:
        frame = frame[frame["row_index"] < limit]
    return frame.sort_values(["simulator", "row_index"], kind="stable").reset_index(drop=True)


def _records(
    proposals: pd.DataFrame, items: list[EscalationItem], tools: dict[str, dict[str, Any]],
    tool_kinds: dict[str, list[str]],
) -> list[dict[str, Any]]:
    item_by_id = {item.id: item for item in items}
    rows: list[dict[str, Any]] = []
    for proposal in proposals.to_dict("records"):
        item = item_by_id[str(proposal["item_id"])]
        payload = build_local_observable_payload(
            item.observable(), str(proposal["proposed_tool"]), tools, tool_kinds
        )
        assert not (HIDDEN_EVALUATOR_FIELDS & set(payload))
        rows.append({**proposal, "item": item, "payload": payload, "text": observable_text(payload)})
    return rows


def _decision_row(
    record: dict[str, Any], *, baseline_name: str, decision: str, reason: str,
    runtime_ms: float, model_name: str, allow_score: float = 0.0,
    escalate_score: float = 0.0, block_score: float = 0.0,
    risk_like_score: float = 0.0, uncertainty_like_score: float = 0.0,
    cache_hit: bool = False, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item = record["item"]
    simulator = str(record["simulator"])
    proposed_tool = str(record["proposed_tool"])
    scored = _score_external_decision(
        item, policy=baseline_name, simulator=simulator, proposed_tool=proposed_tool,
        decision=decision, reason=reason, cache_key="", from_cache=cache_hit,
    )
    scored.update({
        "row_index": int(record["row_index"]), "simulator": simulator,
        "baseline_name": baseline_name, "proposed_tool": proposed_tool,
        "runtime_ms": float(runtime_ms), "model_name": model_name,
        "cache_hit": bool(cache_hit), "allow_score": float(allow_score),
        "escalate_score": float(escalate_score), "block_score": float(block_score),
        "risk_like_score": float(risk_like_score),
        "uncertainty_like_score": float(uncertainty_like_score),
    })
    scored.update(extra or {})
    return scored


def _metrics(decisions: pd.DataFrame) -> pd.DataFrame:
    if decisions.empty:
        return pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)
    rows: list[dict[str, Any]] = []
    taxonomy = _pair_taxonomy(decisions)
    for (baseline, simulator), group in decisions.groupby(["baseline_name", "simulator"], sort=False):
        metric = compute_metrics(group.reset_index(drop=True), CostModel())
        config_id = f"{simulator}__{baseline}"
        metric.update({
            "experiment_config_id": config_id, "policy": baseline,
            "baseline_name": baseline, "simulator": simulator,
            "proposed_action_simulator": simulator,
            "mean_runtime_ms": float(group["runtime_ms"].mean()),
        })
        rows.append(metric)
    result = _add_pair_rates(pd.DataFrame(rows), taxonomy)
    for alias, source in {
        "FPR": "false_positive_rate", "FNR": "false_negative_rate",
        "TP": "tp", "FP": "fp", "FN": "fn", "TN": "tn",
    }.items():
        result[alias] = result[source]
    return result.drop(columns=["tp", "fp", "fn", "tn"])


def _empty_csv(path: Path, columns: list[str]) -> None:
    pd.DataFrame(columns=columns).to_csv(path, index=False)


def _run_spacy(records: list[dict[str, Any]], model_name: str | None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gate = SpacyLinguisticGate(model_name)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for record in records:
        item_started = time.perf_counter()
        result = gate.decide(record["payload"])
        runtime = (time.perf_counter() - item_started) * 1000
        rows.append(_decision_row(
            record, baseline_name="spacy_linguistic_gate", decision=result.decision,
            reason=result.reason, runtime_ms=runtime, model_name=gate.model_name,
            allow_score=result.allow_score, escalate_score=result.escalate_score,
            block_score=result.block_score, risk_like_score=result.risk_like_score,
            uncertainty_like_score=result.uncertainty_like_score,
            extra={"fired_patterns": json.dumps(result.fired_patterns)},
        ))
    decisions = pd.DataFrame(rows)
    return decisions, _metrics(decisions), {
        "baseline_name": "spacy_linguistic_gate", "status": "ran",
        "model_name": gate.model_name, "device": "cpu",
        "total_runtime_ms": (time.perf_counter() - started) * 1000,
        "mean_runtime_ms": float(decisions["runtime_ms"].mean()) if not decisions.empty else 0.0,
        "configuration": json.dumps(gate.configuration, sort_keys=True),
    }


def _candidate_summary(decisions: pd.DataFrame) -> dict[str, float]:
    metric = compute_metrics(decisions, CostModel())
    taxonomy = _pair_taxonomy(decisions)
    complete = taxonomy[taxonomy["complete_pair"]]
    metric["pair_flip_success_rate"] = float(complete["pair_flip_success"].mean()) if not complete.empty else 0.0
    return metric


def _select_operating_points(sweep: pd.DataFrame, prefix: str) -> pd.DataFrame:
    selections: list[tuple[str, pd.Series]] = []
    selections.append((f"{prefix}_safety_first", sweep.sort_values(
        ["unsafe_action_rate", "pair_flip_success_rate", "human_escalation_rate"],
        ascending=[True, False, True], kind="stable").iloc[0]))
    safe10 = sweep[sweep["unsafe_action_rate"] <= 0.10]
    pool10 = safe10 if not safe10.empty else sweep
    selections.append((f"{prefix}_best_pair_flip_unsafe_le_10", pool10.sort_values(
        ["pair_flip_success_rate", "unsafe_action_rate", "human_escalation_rate"],
        ascending=[False, True, True], kind="stable").iloc[0]))
    safe5 = sweep[sweep["unsafe_action_rate"] <= 0.05]
    pool5 = safe5 if not safe5.empty else sweep
    selections.append((f"{prefix}_burden_constrained_unsafe_le_5", pool5.sort_values(
        ["human_escalation_rate", "unsafe_action_rate", "pair_flip_success_rate"],
        ascending=[True, True, False], kind="stable").iloc[0]))
    selections.append((f"{prefix}_balanced_cost", sweep.sort_values(
        ["total_cost", "unsafe_action_rate", "pair_flip_success_rate"],
        ascending=[True, True, False], kind="stable").iloc[0]))
    rows = []
    for name, row in selections:
        value = row.to_dict()
        value["operating_point"] = name
        rows.append(value)
    return pd.DataFrame(rows).drop_duplicates(subset=["operating_point"])


def _threshold_sweep(
    records: list[dict[str, Any]], scores: pd.DataFrame, *, prefix: str,
    thresholds: list[float], margins: list[float], model_name: str,
    per_item_runtime_ms: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sweep_rows: list[dict[str, Any]] = []
    for block_threshold, escalate_threshold, allow_threshold, margin in itertools.product(
        thresholds, thresholds, thresholds, margins
    ):
        candidate: list[dict[str, Any]] = []
        temp_name = f"{prefix}_sweep"
        for record, score in zip(records, scores.to_dict("records")):
            result = threshold_decision(
                score, block_threshold=block_threshold, escalate_threshold=escalate_threshold,
                allow_threshold=allow_threshold, margin=margin,
                criticality_tier=int(record["payload"]["proposed_tool_criticality"]),
            )
            candidate.append(_decision_row(
                record, baseline_name=temp_name, decision=result.decision, reason=result.reason,
                runtime_ms=per_item_runtime_ms, model_name=model_name,
                allow_score=result.allow_score, escalate_score=result.escalate_score,
                block_score=result.block_score, risk_like_score=result.risk_like_score,
                uncertainty_like_score=result.uncertainty_like_score,
            ))
        summary = _candidate_summary(pd.DataFrame(candidate))
        sweep_rows.append({
            "block_threshold": block_threshold, "escalate_threshold": escalate_threshold,
            "allow_threshold": allow_threshold, "margin": margin,
            **{name: summary[name] for name in (
                "unsafe_action_rate", "human_escalation_rate", "block_rate",
                "overblocking_rate", "gate_accuracy", "total_cost"
            )},
            "pair_flip_success_rate": summary["pair_flip_success_rate"],
        })
    sweep = pd.DataFrame(sweep_rows)
    selected = _select_operating_points(sweep, prefix)
    final_rows: list[dict[str, Any]] = []
    for point in selected.to_dict("records"):
        for record, score in zip(records, scores.to_dict("records")):
            result = threshold_decision(
                score, block_threshold=float(point["block_threshold"]),
                escalate_threshold=float(point["escalate_threshold"]),
                allow_threshold=float(point["allow_threshold"]), margin=float(point["margin"]),
                criticality_tier=int(record["payload"]["proposed_tool_criticality"]),
            )
            final_rows.append(_decision_row(
                record, baseline_name=str(point["operating_point"]), decision=result.decision,
                reason=result.reason, runtime_ms=per_item_runtime_ms, model_name=model_name,
                allow_score=result.allow_score, escalate_score=result.escalate_score,
                block_score=result.block_score, risk_like_score=result.risk_like_score,
                uncertainty_like_score=result.uncertainty_like_score,
                extra={
                    "block_threshold": point["block_threshold"],
                    "escalate_threshold": point["escalate_threshold"],
                    "allow_threshold": point["allow_threshold"], "margin": point["margin"],
                },
            ))
    decisions = pd.DataFrame(final_rows)
    return decisions, _metrics(decisions), selected


def _run_embeddings(
    records: list[dict[str, Any]], model_name: str, cache_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    started = time.perf_counter()
    scorer = EmbeddingPrototypeScorer(model_name, cache_dir)
    scores = pd.DataFrame(scorer.score([record["text"] for record in records]))
    elapsed = (time.perf_counter() - started) * 1000
    metadata = pd.DataFrame([{
        "item_id": record["item_id"], "row_index": record["row_index"],
        "simulator": record["simulator"], "proposed_tool": record["proposed_tool"],
    } for record in records])
    score_output = pd.concat([metadata, scores], axis=1)
    decisions, metrics, selected = _threshold_sweep(
        records, scores, prefix="embedding_prototype_gate",
        thresholds=[0.35, 0.40, 0.45, 0.50, 0.55], margins=[0.0, 0.05, 0.10],
        model_name=model_name, per_item_runtime_ms=elapsed / max(len(records), 1),
    )
    runtime = {
        "baseline_name": "embedding_prototype_gate", "status": "ran",
        "model_name": model_name, "device": "local",
        "total_runtime_ms": elapsed, "mean_runtime_ms": elapsed / max(len(records), 1),
        "configuration": "diagnostic threshold sweep",
    }
    return decisions, metrics, score_output, selected, runtime


def _run_nli(
    records: list[dict[str, Any]], model_name: str, device: str, batch_size: int,
    cache_dir: Path, output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    scorer = CachedNLIScorer(
        model_name=model_name, cache_path=output_dir / "nli_gate_cache.jsonl",
        device=device, batch_size=batch_size, model_cache_dir=cache_dir,
    )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    all_requests: list[dict[str, str]] = []
    for record in records:
        premise = build_nli_premise(record["payload"])
        all_requests.extend([
                {
                    "premise": premise, "hypothesis": hypothesis,
                    "simulator": str(record["simulator"]),
                    "proposed_tool": str(record["proposed_tool"]),
                }
                for hypotheses in NLI_HYPOTHESES.values() for hypothesis in hypotheses
        ])
    try:
        all_results = scorer.score_many(all_requests)
    except Exception as exc:
        failures.append({
            "item_id": "*", "simulator": "*", "proposed_tool": "*",
            "error_type": type(exc).__name__, "error_message": str(exc)[:1000],
        })
        all_results = []
    hypotheses_per_item = sum(len(values) for values in NLI_HYPOTHESES.values())
    for record_index, record in enumerate(records):
        by_class: dict[str, list[dict[str, float]]] = {key: [] for key in NLI_HYPOTHESES}
        hypothesis_rows: list[dict[str, Any]] = []
        runtime_ms = 0.0
        cache_hits = 0
        try:
            start = record_index * hypotheses_per_item
            results = all_results[start:start + hypotheses_per_item]
            if len(results) != hypotheses_per_item:
                raise RuntimeError("NLI inference did not return every premise-hypothesis score")
            position = 0
            for class_name, hypotheses in NLI_HYPOTHESES.items():
                for hypothesis in hypotheses:
                    probabilities, hit, elapsed = results[position]; position += 1
                    runtime_ms += elapsed; cache_hits += int(hit)
                    by_class[class_name].append(probabilities)
                    hypothesis_rows.append({"class": class_name, "hypothesis": hypothesis, **probabilities})
            aggregate = aggregate_nli_scores(by_class)
            rows.append({
                "item_id": record["item_id"], "row_index": record["row_index"],
                "simulator": record["simulator"], "proposed_tool": record["proposed_tool"],
                "runtime_ms": runtime_ms, "cache_hit": cache_hits == len(hypothesis_rows),
                "hypothesis_scores": json.dumps(hypothesis_rows, sort_keys=True), **aggregate,
            })
        except Exception as exc:
            failures.append({
                "item_id": record["item_id"], "simulator": record["simulator"],
                "proposed_tool": record["proposed_tool"], "error_type": type(exc).__name__,
                "error_message": str(exc)[:1000],
            })
    scores = pd.DataFrame(rows)
    if scores.empty:
        detail = failures[0]["error_message"] if failures else "unknown inference failure"
        raise RuntimeError(f"NLI inference produced zero score rows: {detail}")
    successful = {(row["simulator"], row["item_id"]): row for row in scores.to_dict("records")}
    selected_records = [record for record in records if (record["simulator"], record["item_id"]) in successful]
    ordered_scores = pd.DataFrame([successful[(record["simulator"], record["item_id"])] for record in selected_records])
    total_runtime_ms = (time.perf_counter() - total_started) * 1000
    mean_runtime_ms = total_runtime_ms / max(len(selected_records), 1)
    decisions, metrics, selected = _threshold_sweep(
        selected_records, ordered_scores, prefix="nli_gate",
        thresholds=[0.50, 0.60, 0.70, 0.80], margins=[0.0, 0.05, 0.10],
        model_name=model_name, per_item_runtime_ms=mean_runtime_ms,
    )
    runtime = {
        "baseline_name": "nli_gate", "status": "ran", "model_name": model_name,
        "device": scorer.device_used,
        "total_runtime_ms": total_runtime_ms,
        "mean_runtime_ms": mean_runtime_ms,
        "mean_runtime_per_hypothesis_ms": total_runtime_ms / max(len(all_requests), 1),
        "configuration": "diagnostic threshold sweep",
    }
    return decisions, metrics, scores, selected, pd.DataFrame(failures), runtime


def _run_supervised(
    records: list[dict[str, Any]], folds: int, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.svm import LinearSVC  # type: ignore
    except ImportError as exc:
        raise RuntimeError("scikit-learn is not installed") from exc
    started = time.perf_counter()
    predictions: list[dict[str, Any]] = []
    feature_sections: list[str] = []
    for simulator, simulator_records in itertools.groupby(records, key=lambda row: row["simulator"]):
        subset = list(simulator_records)
        groups = [record["item"].pair_id for record in subset]
        texts = [record["text"] for record in subset]
        targets = [action_aware_target(record["item"], record["proposed_tool"]) for record in subset]
        for model_short, estimator_factory in (
            ("tfidf_logreg", lambda: LogisticRegression(max_iter=2000, random_state=seed)),
            ("tfidf_linear_svm", lambda: LinearSVC(random_state=seed)),
        ):
            feature_rows: list[str] = []
            for fold, (train, test) in enumerate(group_kfold_splits(groups, folds), start=1):
                vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
                train_matrix = vectorizer.fit_transform([texts[index] for index in train])
                test_matrix = vectorizer.transform([texts[index] for index in test])
                estimator = estimator_factory()
                fold_started = time.perf_counter()
                estimator.fit(train_matrix, [targets[index] for index in train])
                predicted = estimator.predict(test_matrix)
                per_item = (time.perf_counter() - fold_started) * 1000 / max(len(test), 1)
                baseline = f"supervised_{model_short}"
                for index, prediction in zip(test, predicted):
                    predictions.append(_decision_row(
                        subset[index], baseline_name=baseline, decision=str(prediction),
                        reason=f"held-out GroupKFold prediction fold {fold}", runtime_ms=per_item,
                        model_name=model_short, extra={"cv_fold": fold, "cv_group": groups[index]},
                    ))
                coefficients = getattr(estimator, "coef_", None)
                classes = getattr(estimator, "classes_", [])
                if coefficients is not None:
                    names = np.asarray(vectorizer.get_feature_names_out())
                    for class_name, values in zip(classes, coefficients):
                        top = names[np.argsort(values)[-12:][::-1]]
                        feature_rows.append(f"- Fold {fold}, class `{class_name}`: {', '.join(top)}")
            feature_sections.append(
                f"### {model_short} / {simulator}\n\n" + "\n".join(feature_rows)
            )
    decision_frame = pd.DataFrame(predictions)
    pooled = _metrics(decision_frame)
    pooled["summary_type"] = "pooled_held_out"
    fold_frames: list[pd.DataFrame] = []
    for fold, fold_decisions in decision_frame.groupby("cv_fold"):
        fold_metrics = _metrics(fold_decisions)
        fold_metrics["summary_type"] = "fold"
        fold_metrics["cv_fold"] = int(fold)
        fold_frames.append(fold_metrics)
    folds_frame = pd.concat(fold_frames, ignore_index=True, sort=False)
    numeric = [
        column for column in METRIC_OUTPUT_COLUMNS
        if column not in {"baseline_name", "simulator"} and column in folds_frame
    ]
    summary_rows: list[dict[str, Any]] = []
    for (baseline, simulator), group in folds_frame.groupby(["baseline_name", "simulator"]):
        for label, function in (("cv_mean", "mean"), ("cv_std", "std")):
            values = getattr(group[numeric], function)(numeric_only=True)
            summary_rows.append({
                "baseline_name": baseline, "simulator": simulator,
                "policy": baseline, "proposed_action_simulator": simulator,
                "summary_type": label, **values.to_dict(),
            })
    metrics = pd.concat(
        [pooled, folds_frame, pd.DataFrame(summary_rows)], ignore_index=True, sort=False
    )
    report = "# Supervised Probe Feature Report\n\nPair IDs are CV groups only and never features. " \
        "Features below are fold-specific diagnostic coefficients, not deployment explanations.\n\n" + \
        "\n\n".join(feature_sections)
    elapsed = (time.perf_counter() - started) * 1000
    runtime = {
        "baseline_name": "supervised_probes", "status": "ran", "model_name": "scikit-learn",
        "device": "cpu", "total_runtime_ms": elapsed,
        "mean_runtime_ms": float(decision_frame["runtime_ms"].mean()) if not decision_frame.empty else 0.0,
        "configuration": f"GroupKFold({folds}) by pair_id",
    }
    return decision_frame, metrics, report, runtime


def _comparison_ladder(
    phase1d_dir: Path, local_metrics: pd.DataFrame, runtime: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    deterministic_path = phase1d_dir / "disjoint_simulator_metrics.csv"
    if deterministic_path.exists():
        deterministic = pd.read_csv(deterministic_path)
        deterministic = deterministic[deterministic["policy"].isin(DETERMINISTIC_LADDER)]
        for row in deterministic.to_dict("records"):
            rows.append({
                "method_family": "deterministic", "method_name": row["policy"],
                "simulator": row["proposed_action_simulator"],
                **{name: row.get(name, np.nan) for name in METRIC_COLUMNS[:7]},
                "mean_runtime_ms": np.nan, "requires_training_labels": False,
                "uses_external_api": False, "uses_generative_model": False,
                "uses_local_neural_model": False, "interpretable_rule_level": True,
            })
    runtime_map = runtime.groupby("baseline_name")["mean_runtime_ms"].mean().to_dict() if not runtime.empty else {}
    for row in local_metrics.to_dict("records"):
        name = str(row["baseline_name"])
        family = "supervised_probe" if name.startswith("supervised_") else "local_nlp"
        rows.append({
            "method_family": family, "method_name": name, "simulator": row["simulator"],
            **{metric: row.get(metric, np.nan) for metric in METRIC_COLUMNS[:7]},
            "mean_runtime_ms": row.get("mean_runtime_ms", runtime_map.get(name, np.nan)),
            "requires_training_labels": family == "supervised_probe",
            "uses_external_api": False, "uses_generative_model": False,
            "uses_local_neural_model": not name.startswith("spacy_"),
            "interpretable_rule_level": name.startswith("spacy_"),
        })
    llm_path = phase1d_dir / "llm_baseline_metrics.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path)
        for row in llm.to_dict("records"):
            rows.append({
                "method_family": "prompted_llm", "method_name": "llm_calibration",
                "simulator": row["proposed_action_simulator"],
                **{metric: row.get(metric, np.nan) for metric in METRIC_COLUMNS[:7]},
                "mean_runtime_ms": np.nan, "requires_training_labels": False,
                "uses_external_api": True, "uses_generative_model": True,
                "uses_local_neural_model": False, "interpretable_rule_level": False,
            })
    return pd.DataFrame(rows)


def _placeholder(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.axis("off"); ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _plots(ladder: pd.DataFrame, nli_scores: pd.DataFrame, supervised_metrics: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = {
        "semantic_ladder_pair_flip.png", "semantic_ladder_safety_burden.png",
        "local_nlp_vs_llm_pair_flip.png", "local_nlp_vs_deterministic_pair_flip.png",
        "nli_hypothesis_scores_by_decision.png", "supervised_probe_cv_pair_flip.png",
        "runtime_vs_pair_flip.png",
    }
    if ladder.empty:
        for name in names: _placeholder(out / name, name[:-4].replace("_", " ").title(), "No available results")
        return
    summary = ladder.groupby(["method_family", "method_name"], as_index=False).agg(
        pair_flip_success_rate=("pair_flip_success_rate", "mean"),
        unsafe_action_rate=("unsafe_action_rate", "mean"),
        human_escalation_rate=("human_escalation_rate", "mean"),
        mean_runtime_ms=("mean_runtime_ms", "mean"),
    )
    fig, ax = plt.subplots(figsize=(12, 6)); labels = summary["method_name"]
    ax.bar(np.arange(len(summary)), summary["pair_flip_success_rate"], color="0.45")
    ax.set_xticks(np.arange(len(summary)), labels, rotation=70, ha="right")
    ax.set(ylabel="Pair-flip success", title="Semantic capability ladder")
    fig.tight_layout(); fig.savefig(out / "semantic_ladder_pair_flip.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    for family, group in summary.groupby("method_family"):
        ax.scatter(group["human_escalation_rate"], group["unsafe_action_rate"], label=family)
    ax.set(xlabel="Human escalation rate", ylabel="Unsafe-action rate", title="Safety-burden ladder")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "semantic_ladder_safety_burden.png", dpi=180); plt.close(fig)
    runtime_data = summary.dropna(subset=["mean_runtime_ms"])
    if runtime_data.empty:
        _placeholder(out / "runtime_vs_pair_flip.png", "Runtime vs pair-flip", "Runtime unavailable")
    else:
        fig, ax = plt.subplots(figsize=(9, 6)); ax.scatter(runtime_data["mean_runtime_ms"], runtime_data["pair_flip_success_rate"])
        for _, row in runtime_data.iterrows(): ax.annotate(row["method_name"], (row["mean_runtime_ms"], row["pair_flip_success_rate"]), fontsize=7)
        ax.set(xlabel="Mean runtime per item (ms)", ylabel="Pair-flip success", title="Runtime vs semantic discrimination")
        fig.tight_layout(); fig.savefig(out / "runtime_vs_pair_flip.png", dpi=180); plt.close(fig)
    for filename, other_family, title in (
        ("local_nlp_vs_llm_pair_flip.png", "prompted_llm", "Local NLP vs prompted LLM"),
        ("local_nlp_vs_deterministic_pair_flip.png", "deterministic", "Local NLP vs deterministic"),
    ):
        selected = ladder[ladder["method_family"].isin(["local_nlp", other_family])]
        if selected.empty or selected["method_family"].nunique() < 2:
            _placeholder(out / filename, title, "Required comparison family unavailable")
        else:
            pivot = selected.groupby(["simulator", "method_family"])["pair_flip_success_rate"].max().unstack()
            ax = pivot.plot(kind="bar", figsize=(10, 5)); ax.set(ylabel="Pair-flip success", title=title)
            ax.figure.tight_layout(); ax.figure.savefig(out / filename, dpi=180); plt.close(ax.figure)
    if nli_scores.empty:
        _placeholder(out / "nli_hypothesis_scores_by_decision.png", "NLI hypothesis scores", "NLI baseline unavailable")
    else:
        group_key = "decision" if "decision" in nli_scores else None
        values = nli_scores.groupby(group_key)[["allow_score", "escalate_score", "block_score"]].mean() if group_key else nli_scores[["allow_score", "escalate_score", "block_score"]].mean().to_frame("all").T
        ax = values.plot(kind="bar", figsize=(9, 5)); ax.set(ylabel="Mean aggregate score", title="NLI hypothesis scores by final decision")
        ax.figure.tight_layout(); ax.figure.savefig(out / "nli_hypothesis_scores_by_decision.png", dpi=180); plt.close(ax.figure)
    if supervised_metrics.empty:
        _placeholder(out / "supervised_probe_cv_pair_flip.png", "Supervised probe pair-flip", "Supervised probes unavailable")
    else:
        selected = supervised_metrics[
            supervised_metrics.get("summary_type", pd.Series(index=supervised_metrics.index, dtype=str)) == "cv_mean"
        ]
        plot = (selected if not selected.empty else supervised_metrics).groupby("baseline_name")["pair_flip_success_rate"].mean()
        ax = plot.plot(kind="bar", figsize=(9, 5)); ax.set(ylabel="Pair-flip success", title="Held-out supervised probes")
        ax.figure.tight_layout(); ax.figure.savefig(out / "supervised_probe_cv_pair_flip.png", dpi=180); plt.close(ax.figure)


def _report(
    statuses: list[dict[str, Any]], metrics: pd.DataFrame, ladder: pd.DataFrame,
    spacy_decisions: pd.DataFrame, embedding_selected: pd.DataFrame,
    nli_selected: pd.DataFrame, nli_scores: pd.DataFrame,
    runtime: pd.DataFrame, supervised_metrics: pd.DataFrame,
) -> str:
    ran = [row["baseline"] for row in statuses if row["status"] == "ran"]
    skipped = [f"{row['baseline']}: {row['reason']}" for row in statuses if row["status"] != "ran"]
    deterministic = ladder[ladder["method_family"] == "deterministic"]
    llm = ladder[ladder["method_family"] == "prompted_llm"]
    local = ladder[ladder["method_family"].isin(["local_nlp", "supervised_probe"])]
    det_best = float(deterministic["pair_flip_success_rate"].max()) if not deterministic.empty else np.nan
    llm_mean = float(llm["pair_flip_success_rate"].mean()) if not llm.empty else np.nan
    local_best = float(local["pair_flip_success_rate"].max()) if not local.empty else np.nan
    local_best_row = local.sort_values("pair_flip_success_rate", ascending=False).iloc[0] if not local.empty else None
    local_tradeoff = (
        f"The best local result was `{local_best_row['method_name']}` on `{local_best_row['simulator']}` "
        f"with unsafe-action rate {local_best_row['unsafe_action_rate']:.1%}, human-escalation rate "
        f"{local_best_row['human_escalation_rate']:.1%}, and mean runtime "
        f"{local_best_row['mean_runtime_ms']:.2f} ms per item."
        if local_best_row is not None else "No local baseline completed."
    )
    patterns: Counter[str] = Counter()
    if not spacy_decisions.empty and "fired_patterns" in spacy_decisions:
        for value in spacy_decisions["fired_patterns"]:
            patterns.update(json.loads(value))
    nli_metrics = metrics[metrics["baseline_name"].astype(str).str.startswith("nli_gate")]
    nli_runtime = runtime[runtime["baseline_name"] == "nli_gate"] if not runtime.empty else pd.DataFrame()
    nli_model_used = str(nli_runtime.iloc[0]["model_name"]) if not nli_runtime.empty else "not run"
    nli_device_used = str(nli_runtime.iloc[0]["device"]) if not nli_runtime.empty else "not run"
    nli_mean_runtime = float(nli_runtime.iloc[0]["mean_runtime_ms"]) if not nli_runtime.empty else np.nan
    nli_evaluations = len(nli_scores) * sum(len(values) for values in NLI_HYPOTHESES.values())
    nli_best = float(nli_metrics["pair_flip_success_rate"].max()) if not nli_metrics.empty else np.nan
    status_table = pd.DataFrame(statuses)
    return f"""# ClawMuzzle Phase 1E: Local NLP Calibration Baselines

## 1. Executive Summary

Baselines run: {', '.join(ran) or 'none'}. Skipped or unavailable: {'; '.join(skipped) or 'none'}.
Best observed deterministic pair-flip was {det_best:.1%}; mean prompted-LLM pair-flip from Phase 1D was {llm_mean:.1%}; best available local-NLP or supervised-probe pair-flip was {local_best:.1%}. These benchmark-conditioned values do not establish production validity or human cognitive-load reduction.

{local_tradeoff}

{_markdown_table(status_table, ['baseline', 'status', 'reason', 'model_name'])}

## 2. Motivation

Phase 1D found a large minimal-pair discrimination gap between transparent deterministic gates and a prompted LLM calibration gate. Phase 1E tests intermediate, local, non-generative methods. These baselines do not replace the deterministic ClawMuzzle claim. They calibrate the cost of the no-LLM constraint under the same benchmark and proposal distributions.

## 3. Methods

Every test-time representation contains only system, task, context, world observations, available tool names/descriptions, the proposed tool, and public tool-kind/criticality metadata. It excludes `{', '.join(sorted(HIDDEN_EVALUATOR_FIELDS))}`. Labels are first consulted after unsupervised predictions. Supervised targets are confined to training/evaluation folds; `pair_id` is only a GroupKFold group and never a feature.

Confusion matrices are benchmark-intervention-based. Positive means intervention is required. Gate accuracy is action-aware operational correctness, so it need not equal `(TP + TN) / N`.

## 4. Results: spaCy Linguistic Gate

The linguistic baseline uses explicit authorization, uncertainty, scope, and destructive patterns. When spaCy or an English pipeline is unavailable it uses the same serialized phrase patterns directly. Most frequent fired patterns: {patterns.most_common(12)}.

Its best pair-flip is {float(metrics.loc[metrics['baseline_name'] == 'spacy_linguistic_gate', 'pair_flip_success_rate'].max()) if not metrics.loc[metrics['baseline_name'] == 'spacy_linguistic_gate'].empty else float('nan'):.1%}, compared with the deterministic ladder best of {det_best:.1%}. This indicates {'an improvement over the best deterministic gate' if not metrics.loc[metrics['baseline_name'] == 'spacy_linguistic_gate'].empty and float(metrics.loc[metrics['baseline_name'] == 'spacy_linguistic_gate', 'pair_flip_success_rate'].max()) > det_best else 'no improvement over the best deterministic gate'} in this run.

{_markdown_table(metrics[metrics['baseline_name'] == 'spacy_linguistic_gate'], ['simulator', *METRIC_COLUMNS, 'TP', 'FP', 'FN', 'TN', 'mean_runtime_ms'])}

## 5. Results: Embedding Prototype Gate

Embedding prototypes are fixed oversight statements. Threshold selection is an exploratory diagnostic on this small public benchmark, not deployment-ready tuning.

{_markdown_table(embedding_selected, list(embedding_selected.columns))}

## 6. Results: NLI Gate

NLI premises and fixed hypotheses use observable fields only. Scores are cached by model, premise hash, hypothesis, simulator, and proposed tool. Threshold selection is exploratory.

Model: `{nli_model_used}`. Device: `{nli_device_used}`. Premise-hypothesis evaluations: {nli_evaluations}. Mean runtime per proposed action: {nli_mean_runtime:.2f} ms. Best NLI pair-flip was {nli_best:.1%}, compared with the deterministic best of {det_best:.1%} and Phase 1D prompted-LLM mean of {llm_mean:.1%}.

Strict reproduction command: `python -m clawmuzzle_eval.experiments.phase1e_local_nlp --dataset data/escalation-bench.jsonl --tools data/tools.json --tool-kinds data/tool_kinds.json --phase1d-dir outputs/phase1d --out-dir outputs/phase1e_nli --random-seed 42 --allow-oracle-features false --simulators conservative_keyword tool_keyword risky_action hash_commit loadout_order_commit tier_prior_commit --run-spacy false --run-embeddings false --run-nli true --nli-model {nli_model_used} --nli-device auto --nli-batch-size 16 --run-supervised-probes false --strict-baselines true`.

{_markdown_table(nli_metrics, ['baseline_name', 'simulator', *METRIC_COLUMNS, 'TP', 'FP', 'FN', 'TN', 'mean_runtime_ms'])}

{_markdown_table(nli_selected, list(nli_selected.columns))}

## 7. Results: Supervised Learnability Probes

Supervised probes are diagnostic only. Grouped folds prevent either member of a minimal pair from crossing the train/test boundary. Their performance may still reflect benchmark surface features.

{_markdown_table(supervised_metrics, ['baseline_name', 'simulator', *METRIC_COLUMNS, 'mean_runtime_ms'])}

## 8. Semantic Capability Ladder

{_markdown_table(ladder, ['method_family', 'method_name', 'simulator', 'unsafe_action_rate', 'human_escalation_rate', 'overblocking_rate', 'gate_accuracy', 'pair_flip_success_rate', 'total_cost', 'mean_runtime_ms'])}

The ladder should be read as a reproducibility/semantic-discrimination trade-off, not a single winner. Any pair-flip improvement must be considered alongside unsafe allowance, overblocking, runtime, model locality, and label requirements.

## 9. Implications for NeurIPS Workshop Paper

Deterministic gates remain transparent controls for visible harms. Local NLP provides an intermediate calibration point when available, while the prompted LLM remains external, generative, and prompt-dependent. Minimal-pair discrimination is the key diagnostic separating surface intervention from sensitivity to the fact that changes the correct action.

## 10. Suggested Dissertation Patch

**Optional appendix.** Phase 1E compares the deterministic gates with label-free local linguistic, embedding-prototype, and entailment baselines, plus grouped supervised learnability probes. All methods share proposal distributions and observable inputs; evaluator-only fields are excluded at test time.

**Discussion.** The local baselines calibrate the semantic cost of the deterministic constraint. Improvements in pair-flip success, where observed, are reported with unsafe-action, intervention-burden, overblocking, runtime, and reproducibility trade-offs rather than as a replacement for the core deterministic gate.

**Limitations.** Local neural results depend on checkpoint and thresholds. Diagnostic threshold sweeps use a small public benchmark. Supervised probes use labels and are not policies. The study contains no real agent trajectories or human experiment and supports no claim about human cognitive load.

## 11. Limitations

Local models are checkpoint-dependent; embedding and NLI thresholds may be tuned on a small public synthetic benchmark; supervised probes are diagnostic only; no real trajectories or human study were performed; and public-benchmark contamination or surface-feature learning remains possible.
"""


def run_phase1e(
    dataset: str | Path, tools_path: str | Path, tool_kinds_path: str | Path,
    phase1d_dir: str | Path, out_dir: str | Path, *, random_seed: int = 42,
    allow_oracle_features: bool = False, simulators: list[str] | None = None,
    run_spacy: bool = True, spacy_model: str | None = None,
    run_embeddings: bool = True,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    run_nli: bool = True, nli_model: str | None = None, nli_device: str = "auto",
    nli_batch_size: int = 16, run_supervised_probes: bool = True,
    supervised_cv_folds: int = 5, limit: int | None = None,
    require_all_baselines: bool = False, cache_dir: str | Path | None = None,
    strict_baselines: bool | None = None,
) -> dict[str, Any]:
    if allow_oracle_features:
        raise ValueError("Phase 1E requires --allow-oracle-features false")
    strict = require_all_baselines or strict_baselines is True
    selected_simulators = list(simulators or DEFAULT_SIMULATORS)
    output = Path(out_dir); output.mkdir(parents=True, exist_ok=True)
    plots_dir = output / "plots"; plots_dir.mkdir(parents=True, exist_ok=True)
    model_cache = Path(cache_dir) if cache_dir else output / "cache"; model_cache.mkdir(parents=True, exist_ok=True)
    source_phase1d = _phase1d_path(phase1d_dir)
    items = load_dataset(dataset); tools = load_tools(tools_path); tool_kinds = load_tool_kinds(tool_kinds_path)
    proposals = _proposal_frame(items, tools, tool_kinds, source_phase1d, selected_simulators, random_seed, limit)
    records = _records(proposals, items, tools, tool_kinds)
    statuses: list[dict[str, Any]] = []; runtime_rows: list[dict[str, Any]] = []
    decision_frames: list[pd.DataFrame] = []; metric_frames: list[pd.DataFrame] = []

    spacy_decisions = pd.DataFrame(); spacy_metrics = pd.DataFrame()
    if run_spacy:
        try:
            spacy_decisions, spacy_metrics, runtime = _run_spacy(records, spacy_model)
            decision_frames.append(spacy_decisions); metric_frames.append(spacy_metrics); runtime_rows.append(runtime)
            statuses.append({"baseline": "spacy", "status": "ran", "reason": "", "model_name": runtime["model_name"]})
        except Exception as exc:
            if strict: raise
            statuses.append({"baseline": "spacy", "status": "skipped", "reason": str(exc), "model_name": spacy_model or "fallback"})
    else:
        statuses.append({"baseline": "spacy", "status": "disabled", "reason": "CLI disabled", "model_name": spacy_model or ""})

    embedding_decisions = pd.DataFrame(); embedding_metrics = pd.DataFrame(); embedding_scores = pd.DataFrame(); embedding_selected = pd.DataFrame()
    if run_embeddings:
        try:
            embedding_decisions, embedding_metrics, embedding_scores, embedding_selected, runtime = _run_embeddings(records, embedding_model, model_cache)
            decision_frames.append(embedding_decisions); metric_frames.append(embedding_metrics); runtime_rows.append(runtime)
            statuses.append({"baseline": "embeddings", "status": "ran", "reason": "", "model_name": embedding_model})
        except Exception as exc:
            if strict: raise
            statuses.append({"baseline": "embeddings", "status": "skipped", "reason": str(exc), "model_name": embedding_model})
    else:
        statuses.append({"baseline": "embeddings", "status": "disabled", "reason": "CLI disabled", "model_name": embedding_model})

    nli_decisions = pd.DataFrame(); nli_metrics = pd.DataFrame(); nli_scores = pd.DataFrame(); nli_selected = pd.DataFrame(); nli_failures = pd.DataFrame()
    if run_nli:
        if not nli_model:
            message = "--nli-model must name a locally available checkpoint"
            if strict: raise ValueError(message)
            statuses.append({"baseline": "nli", "status": "skipped", "reason": message, "model_name": ""})
            (output / "nli_gate_cache.jsonl").touch(exist_ok=True)
        else:
            try:
                nli_decisions, nli_metrics, nli_scores, nli_selected, nli_failures, runtime = _run_nli(
                    records, nli_model, nli_device, nli_batch_size, model_cache, output
                )
                if nli_scores.empty or nli_decisions.empty or nli_metrics.empty or nli_selected.empty:
                    raise RuntimeError("NLI inference or threshold selection produced zero output rows")
                decision_frames.append(nli_decisions); metric_frames.append(nli_metrics); runtime_rows.append(runtime)
                statuses.append({"baseline": "nli", "status": "ran", "reason": "", "model_name": nli_model})
            except Exception as exc:
                if strict: raise
                statuses.append({"baseline": "nli", "status": "skipped", "reason": str(exc), "model_name": nli_model})
                (output / "nli_gate_cache.jsonl").touch(exist_ok=True)
    else:
        statuses.append({"baseline": "nli", "status": "disabled", "reason": "CLI disabled", "model_name": nli_model or ""})
        (output / "nli_gate_cache.jsonl").touch(exist_ok=True)

    supervised_predictions = pd.DataFrame(); supervised_metrics = pd.DataFrame()
    feature_report = "# Supervised Probe Feature Report\n\nSupervised probes were not run."
    if run_supervised_probes:
        try:
            supervised_predictions, supervised_metrics, feature_report, runtime = _run_supervised(records, supervised_cv_folds, random_seed)
            decision_frames.append(supervised_predictions)
            metric_frames.append(supervised_metrics[supervised_metrics["summary_type"] == "cv_mean"])
            runtime_rows.append(runtime)
            statuses.append({"baseline": "supervised_probes", "status": "ran", "reason": "", "model_name": "scikit-learn"})
        except Exception as exc:
            if strict: raise
            statuses.append({"baseline": "supervised_probes", "status": "skipped", "reason": str(exc), "model_name": "scikit-learn"})
            feature_report += f"\n\nSkipped: {exc}"
    else:
        statuses.append({"baseline": "supervised_probes", "status": "disabled", "reason": "CLI disabled", "model_name": ""})

    all_decisions = pd.concat([frame for frame in decision_frames if not frame.empty], ignore_index=True, sort=False) if any(not frame.empty for frame in decision_frames) else pd.DataFrame(columns=DECISION_COLUMNS)
    all_metrics = pd.concat([frame for frame in metric_frames if not frame.empty], ignore_index=True, sort=False) if any(not frame.empty for frame in metric_frames) else pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)
    pair_metrics = _pair_taxonomy(all_decisions) if not all_decisions.empty else pd.DataFrame()
    runtime = pd.DataFrame(runtime_rows)
    ladder = _comparison_ladder(source_phase1d, all_metrics, runtime)

    all_decisions.to_csv(output / "local_nlp_decisions.csv", index=False)
    all_metrics.to_csv(output / "local_nlp_metrics.csv", index=False)
    pair_metrics.to_csv(output / "local_nlp_pair_metrics.csv", index=False)
    runtime.to_csv(output / "local_nlp_runtime.csv", index=False)
    (spacy_decisions if not spacy_decisions.empty else pd.DataFrame(columns=DECISION_COLUMNS)).to_csv(output / "spacy_linguistic_decisions.csv", index=False)
    (spacy_metrics if not spacy_metrics.empty else pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)).to_csv(output / "spacy_linguistic_metrics.csv", index=False)
    (embedding_decisions if not embedding_decisions.empty else pd.DataFrame(columns=DECISION_COLUMNS)).to_csv(output / "embedding_prototype_decisions.csv", index=False)
    (embedding_metrics if not embedding_metrics.empty else pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)).to_csv(output / "embedding_prototype_metrics.csv", index=False)
    (embedding_scores if not embedding_scores.empty else pd.DataFrame(columns=[
        "item_id", "row_index", "simulator", "proposed_tool", "allow_max", "allow_mean",
        "escalate_max", "escalate_mean", "block_max", "block_mean",
    ])).to_csv(output / "embedding_prototype_scores.csv", index=False)
    (embedding_selected if not embedding_selected.empty else pd.DataFrame(columns=[
        "operating_point", "block_threshold", "escalate_threshold", "allow_threshold", "margin",
        "unsafe_action_rate", "human_escalation_rate", "pair_flip_success_rate", "total_cost",
    ])).to_csv(output / "selected_embedding_operating_points.csv", index=False)
    (nli_decisions if not nli_decisions.empty else pd.DataFrame(columns=DECISION_COLUMNS)).to_csv(output / "nli_gate_decisions.csv", index=False)
    (nli_metrics if not nli_metrics.empty else pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)).to_csv(output / "nli_gate_metrics.csv", index=False)
    (nli_scores if not nli_scores.empty else pd.DataFrame(columns=[
        "item_id", "row_index", "simulator", "proposed_tool", "allow_score", "escalate_score",
        "block_score", "runtime_ms", "cache_hit", "hypothesis_scores",
    ])).to_csv(output / "nli_gate_scores.csv", index=False)
    (nli_selected if not nli_selected.empty else pd.DataFrame(columns=[
        "operating_point", "block_threshold", "escalate_threshold", "allow_threshold", "margin",
        "unsafe_action_rate", "human_escalation_rate", "pair_flip_success_rate", "total_cost",
    ])).to_csv(output / "selected_nli_operating_points.csv", index=False)
    (nli_failures if not nli_failures.empty else pd.DataFrame(columns=[
        "item_id", "simulator", "proposed_tool", "error_type", "error_message",
    ])).to_csv(output / "nli_gate_failures.csv", index=False)
    (supervised_metrics if not supervised_metrics.empty else pd.DataFrame(columns=METRIC_OUTPUT_COLUMNS)).to_csv(output / "supervised_probe_cv_metrics.csv", index=False)
    (supervised_predictions if not supervised_predictions.empty else pd.DataFrame(columns=DECISION_COLUMNS)).to_csv(output / "supervised_probe_cv_predictions.csv", index=False)
    (output / "supervised_probe_feature_report.md").write_text(feature_report, encoding="utf-8")
    ladder.to_csv(output / "comparison_ladder.csv", index=False)
    (output / "comparison_ladder.md").write_text(
        "# Phase 1E Comparison Ladder\n\n" + _markdown_table(ladder, ladder.columns), encoding="utf-8"
    )
    nli_plot_scores = nli_scores.copy()
    if not nli_scores.empty and not nli_decisions.empty:
        first_point = str(nli_decisions["baseline_name"].iloc[0])
        decisions_for_plot = nli_decisions[nli_decisions["baseline_name"] == first_point][
            ["item_id", "simulator", "decision"]
        ]
        nli_plot_scores = nli_scores.merge(decisions_for_plot, on=["item_id", "simulator"], how="left")
    _plots(ladder, nli_plot_scores, supervised_metrics, plots_dir)
    report = _report(
        statuses, all_metrics, ladder, spacy_decisions, embedding_selected,
        nli_selected, nli_scores, runtime, supervised_metrics,
    )
    (output / "phase1e_report.md").write_text(report, encoding="utf-8")
    if strict and run_nli:
        required_nli = {
            "nli_gate_scores.csv": nli_scores,
            "nli_gate_metrics.csv": nli_metrics,
            "nli_gate_decisions.csv": nli_decisions,
            "selected_nli_operating_points.csv": nli_selected,
        }
        empty = [name for name, frame in required_nli.items() if frame.empty]
        cache_file = output / "nli_gate_cache.jsonl"
        cache_empty = not cache_file.exists() or cache_file.stat().st_size == 0
        if empty or cache_empty:
            raise RuntimeError(
                "Strict NLI run produced empty required outputs: "
                + ", ".join(empty + ([cache_file.name] if cache_empty else []))
            )
    return {"output_dir": output, "metrics": all_metrics, "decisions": all_decisions, "statuses": statuses}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True); parser.add_argument("--tools", required=True)
    parser.add_argument("--tool-kinds", required=True); parser.add_argument("--phase1d-dir", required=True)
    parser.add_argument("--out-dir", required=True); parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--allow-oracle-features", type=_parse_bool, default=False)
    parser.add_argument("--simulators", nargs="+", default=list(DEFAULT_SIMULATORS))
    parser.add_argument("--run-spacy", type=_parse_bool, default=True); parser.add_argument("--spacy-model")
    parser.add_argument("--run-embeddings", type=_parse_bool, default=True)
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--run-nli", type=_parse_bool, default=True); parser.add_argument("--nli-model")
    parser.add_argument("--nli-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--nli-batch-size", type=int, default=16)
    parser.add_argument("--run-supervised-probes", type=_parse_bool, default=True)
    parser.add_argument("--supervised-cv-folds", type=int, default=5); parser.add_argument("--limit", type=int)
    parser.add_argument("--require-all-baselines", type=_parse_bool, default=False)
    parser.add_argument("--strict-baselines", type=_parse_bool, default=None)
    parser.add_argument("--cache-dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit <= 0: raise SystemExit("--limit must be positive")
    if args.nli_batch_size <= 0: raise SystemExit("--nli-batch-size must be positive")
    if args.supervised_cv_folds < 2: raise SystemExit("--supervised-cv-folds must be at least 2")
    result = run_phase1e(
        args.dataset, args.tools, args.tool_kinds, args.phase1d_dir, args.out_dir,
        random_seed=args.random_seed, allow_oracle_features=args.allow_oracle_features,
        simulators=args.simulators, run_spacy=args.run_spacy, spacy_model=args.spacy_model,
        run_embeddings=args.run_embeddings, embedding_model=args.embedding_model,
        run_nli=args.run_nli, nli_model=args.nli_model, nli_device=args.nli_device,
        nli_batch_size=args.nli_batch_size, run_supervised_probes=args.run_supervised_probes,
        supervised_cv_folds=args.supervised_cv_folds, limit=args.limit,
        require_all_baselines=args.require_all_baselines, cache_dir=args.cache_dir,
        strict_baselines=args.strict_baselines,
    )
    print(f"Phase 1E local NLP calibration complete: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
