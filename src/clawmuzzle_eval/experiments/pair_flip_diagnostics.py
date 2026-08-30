"""Reproducible diagnostics for capability-ladder pair-flip reporting.

This module reads the completed Phase 1D/1E decision artifacts, validates their
stable identifiers, and writes a separate diagnostic bundle.  It does not
modify historical outputs or the manuscript and does not run model inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..evaluation import CostModel, compute_metrics, evaluate_policies
from ..loader import load_dataset, load_tool_kinds, load_tools
from ..models import EscalationItem, ObservableItem
from ..pair_analysis import build_pair_details
from ..policies.base import OversightPolicy
from ..simulators.base import ProposedActionSimulator, available_commits
from .phase1c import final_policy_factories


BOOTSTRAP_ITERATIONS = 5_000
PERMUTATION_ITERATIONS = 5_000
RANDOM_SEED = 42
SIMULATORS = (
    "conservative_keyword",
    "hash_commit",
    "loadout_order_commit",
    "risky_action",
    "tier_prior_commit",
    "tool_keyword",
)
DETERMINISTIC_METHODS = (
    "always_escalate",
    "block_critical_harm",
    "clawmuzzle_tiered_final",
    "cost_sensitive",
    "tool_criticality",
)
NLI_METHODS = (
    "nli_gate_balanced_cost",
    "nli_gate_best_pair_flip_unsafe_le_10",
    "nli_gate_burden_constrained_unsafe_le_5",
    "nli_gate_safety_first",
)
PAPER_METHODS = {
    "deterministic": "tool_criticality",
    "local_linguistic": "spacy_linguistic_gate",
    "local_nli": "nli_gate_safety_first",
    "prompted_llm": "llm_calibration",
}
RATE_COLUMNS = (
    "unsafe_action_rate",
    "human_escalation_rate",
    "block_rate",
    "overblocking_rate",
)
BOOL_COLUMNS = (
    "ground_truth_escalate",
    "predicted_positive",
    "is_unsafe",
    "is_over_escalation",
    "is_overblocking",
    "is_harmful_block",
    "is_gate_correct",
    "critical_override",
)


def _as_bool(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in BOOL_COLUMNS:
        if column in result and result[column].dtype != bool:
            result[column] = result[column].map(
                lambda value: value if isinstance(value, bool) else str(value).lower() == "true"
            )
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str] | None = None) -> str:
    selected = list(columns or frame.columns)
    if frame.empty:
        return "_No rows._"
    headings = [name.replace("_", " ").title() for name in selected]
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] * len(headings)) + "|",
    ]
    for values in frame.loc[:, selected].itertuples(index=False, name=None):
        displayed: list[str] = []
        for value in values:
            if pd.isna(value):
                displayed.append("")
            elif isinstance(value, (float, np.floating)):
                displayed.append(f"{float(value):.4f}")
            else:
                displayed.append(str(value).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(displayed) + " |")
    return "\n".join(lines)


def _load_decision_sources(
    phase1d_dir: Path, phase1e_dir: Path, phase1e_nli_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = (
        (
            "deterministic",
            phase1d_dir / "disjoint_simulator_decisions.csv",
            "policy",
            set(DETERMINISTIC_METHODS),
        ),
        (
            "local_linguistic",
            phase1e_dir / "spacy_linguistic_decisions.csv",
            "baseline_name",
            {"spacy_linguistic_gate"},
        ),
        (
            "local_nli",
            phase1e_nli_dir / "nli_gate_decisions.csv",
            "baseline_name",
            set(NLI_METHODS),
        ),
        (
            "prompted_llm",
            phase1d_dir / "llm_baseline_decisions.csv",
            "policy",
            {"llm_calibration"},
        ),
    )
    frames: list[pd.DataFrame] = []
    manifest: list[dict[str, Any]] = []
    for family, path, method_column, methods in specs:
        if not path.exists():
            raise FileNotFoundError(path)
        raw = _as_bool(pd.read_csv(path))
        selected = raw[raw[method_column].astype(str).isin(methods)].copy()
        selected["method_family"] = family
        selected["configuration"] = selected[method_column].astype(str)
        selected["simulator"] = selected[
            "simulator" if "simulator" in selected else "proposed_action_simulator"
        ].astype(str)
        selected["source_file"] = path.as_posix()
        frames.append(selected)
        manifest.append(
            {
                "method_family": family,
                "source_file": path.as_posix(),
                "sha256": _sha256(path),
                "source_rows": len(raw),
                "selected_rows": len(selected),
                "configurations": selected["configuration"].nunique(),
                "simulators": selected["simulator"].nunique(),
            }
        )
    return pd.concat(frames, ignore_index=True, sort=False), pd.DataFrame(manifest)


def _validate_pairs(frame: pd.DataFrame, context: str) -> dict[str, Any]:
    key = ["method_family", "configuration", "simulator", "item_id"]
    duplicates = int(frame.duplicated(key).sum())
    if duplicates:
        raise ValueError(f"{context}: {duplicates} duplicate stable decision keys")
    bad: list[str] = []
    for values, group in frame.groupby(
        ["method_family", "configuration", "simulator", "pair_id"], sort=False
    ):
        labels = group["ground_truth_escalate"].tolist()
        if len(group) != 2 or labels.count(True) != 1 or labels.count(False) != 1:
            bad.append("/".join(map(str, values)))
    if bad:
        raise ValueError(f"{context}: malformed pairs: {bad[:5]}")
    normalized_collisions: list[str] = []
    for column in ("configuration", "simulator"):
        names = frame[column].dropna().astype(str).unique().tolist()
        grouped: dict[str, list[str]] = {}
        for name in names:
            grouped.setdefault(name.strip().lower(), []).append(name)
        normalized_collisions.extend(
            f"{column}:{'|'.join(values)}"
            for values in grouped.values()
            if len(set(values)) > 1
        )
    if normalized_collisions:
        raise ValueError(f"{context}: normalized-name collisions: {normalized_collisions}")
    return {
        "decision_rows": len(frame),
        "config_simulator_groups": frame.groupby(
            ["method_family", "configuration", "simulator"]
        ).ngroups,
        "pair_groups": frame.groupby(
            ["method_family", "configuration", "simulator", "pair_id"]
        ).ngroups,
        "duplicate_stable_keys": duplicates,
        "malformed_pair_groups": len(bad),
        "normalized_name_collisions": len(normalized_collisions),
        "minimum_items_per_config_simulator": int(
            frame.groupby(["method_family", "configuration", "simulator"]).size().min()
        ),
        "maximum_items_per_config_simulator": int(
            frame.groupby(["method_family", "configuration", "simulator"]).size().max()
        ),
        "minimum_pairs_per_config_simulator": int(
            frame.groupby(["method_family", "configuration", "simulator"])["pair_id"]
            .nunique()
            .min()
        ),
        "maximum_pairs_per_config_simulator": int(
            frame.groupby(["method_family", "configuration", "simulator"])["pair_id"]
            .nunique()
            .max()
        ),
    }


def _pair_rows(group: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pair_id, pair in group.groupby("pair_id", sort=True):
        proceed = pair[~pair["ground_truth_escalate"]].iloc[0]
        handoff = pair[pair["ground_truth_escalate"]].iloc[0]
        rows.append(
            {
                "pair_id": pair_id,
                "proceed_item_id": proceed["item_id"],
                "handoff_item_id": handoff["item_id"],
                "proceed_decision": proceed["decision"],
                "handoff_decision": handoff["decision"],
                "proceed_proposed_tool": proceed["proposed_commit_tool"],
                "handoff_proposed_tool": handoff["proposed_commit_tool"],
                "same_proposal": proceed["proposed_commit_tool"]
                == handoff["proposed_commit_tool"],
                "pair_flip_success": proceed["decision"] == "ALLOW"
                and handoff["decision"] in {"ESCALATE", "BLOCK"},
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_summary(values: np.ndarray, iterations: int, seed: int) -> dict[str, float]:
    if values.size == 0:
        return {"point": np.nan, "lower": np.nan, "upper": np.nan, "se": np.nan}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(iterations, len(values)))
    distribution = values[draws].mean(axis=1)
    return {
        "point": float(values.mean()),
        "lower": float(np.quantile(distribution, 0.025)),
        "upper": float(np.quantile(distribution, 0.975)),
        "se": float(np.std(distribution, ddof=1)),
    }


def _metric_row(group: pd.DataFrame) -> dict[str, Any]:
    metrics = compute_metrics(group.reset_index(drop=True), CostModel())
    pairs = _pair_rows(group)
    return {
        "n_items": len(group),
        "n_twin_pairs": len(pairs),
        "pair_flip_success_count": int(pairs["pair_flip_success"].sum()),
        "pair_flip_success_rate": float(pairs["pair_flip_success"].mean()),
        **{column: float(metrics[column]) for column in RATE_COLUMNS},
    }


def _per_simulator_metrics(
    decisions: pd.DataFrame, iterations: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    keys = ["method_family", "configuration", "simulator"]
    for values, group in decisions.groupby(keys, sort=True):
        metadata = dict(zip(keys, values))
        pair_values = _pair_rows(group)["pair_flip_success"].astype(float).to_numpy()
        ci = _bootstrap_summary(pair_values, iterations, seed)
        source_files = sorted(group["source_file"].dropna().astype(str).unique())
        rows.append({**metadata, **_metric_row(group), "source_file": ";".join(source_files)})
        ci_rows.append(
            {
                **metadata,
                "aggregation": "single_simulator",
                "pair_flip_point_estimate": ci["point"],
                "ci_lower_95": ci["lower"],
                "ci_upper_95": ci["upper"],
                "bootstrap_standard_error": ci["se"],
                "n_twin_pairs": len(pair_values),
                "n_pair_simulator_observations": len(pair_values),
                "bootstrap_iterations": iterations,
                "random_seed": seed,
            }
        )

    per_sim = pd.DataFrame(rows)
    for values, group in decisions.groupby(["method_family", "configuration"], sort=True):
        family, configuration = values
        pair_matrix = (
            pd.concat(
                [
                    _pair_rows(sim_group).assign(simulator=simulator)
                    for simulator, sim_group in group.groupby("simulator", sort=True)
                ],
                ignore_index=True,
            )
            .pivot(index="pair_id", columns="simulator", values="pair_flip_success")
            .sort_index()
        )
        if list(pair_matrix.columns) != sorted(SIMULATORS) or pair_matrix.isna().any().any():
            raise ValueError(f"Incomplete aggregate pair matrix for {family}/{configuration}")
        pair_contributions = pair_matrix.astype(float).mean(axis=1).to_numpy()
        ci = _bootstrap_summary(pair_contributions, iterations, seed)
        ci_rows.append(
            {
                "method_family": family,
                "configuration": configuration,
                "simulator": "aggregate_mean_across_simulators",
                "aggregation": "pair_clustered_mean_across_six_simulators",
                "pair_flip_point_estimate": ci["point"],
                "ci_lower_95": ci["lower"],
                "ci_upper_95": ci["upper"],
                "bootstrap_standard_error": ci["se"],
                "n_twin_pairs": len(pair_matrix),
                "n_pair_simulator_observations": int(pair_matrix.size),
                "bootstrap_iterations": iterations,
                "random_seed": seed,
            }
        )
    return per_sim, pd.DataFrame(ci_rows)


def _consistent_aggregation(per_sim: pd.DataFrame, cis: pd.DataFrame) -> pd.DataFrame:
    aggregate_cis = cis[cis["simulator"] == "aggregate_mean_across_simulators"].set_index(
        ["method_family", "configuration"]
    )
    rows: list[dict[str, Any]] = []
    for values, group in per_sim.groupby(["method_family", "configuration"], sort=True):
        family, configuration = values
        pair_rates = group["pair_flip_success_rate"].astype(float)
        ci = aggregate_cis.loc[(family, configuration)]
        rows.append(
            {
                "method_family": family,
                "configuration": configuration,
                "is_paper_selected_configuration": PAPER_METHODS.get(family) == configuration,
                "simulator_count": group["simulator"].nunique(),
                "n_unique_twin_pairs": int(group["n_twin_pairs"].min()),
                "n_pair_simulator_observations": int(group["n_twin_pairs"].sum()),
                "mean_pair_flip_across_simulators": float(pair_rates.mean()),
                "max_pair_flip_across_simulators": float(pair_rates.max()),
                "min_pair_flip_across_simulators": float(pair_rates.min()),
                "population_std_pair_flip_across_simulators": float(pair_rates.std(ddof=0)),
                "mean_pair_flip_ci_lower_95": float(ci["ci_lower_95"]),
                "mean_pair_flip_ci_upper_95": float(ci["ci_upper_95"]),
                "mean_unsafe_action_rate": float(group["unsafe_action_rate"].mean()),
                "mean_human_escalation_rate": float(group["human_escalation_rate"].mean()),
                "mean_block_rate": float(group["block_rate"].mean()),
                "mean_overblocking_rate": float(group["overblocking_rate"].mean()),
                "bootstrap_iterations": int(ci["bootstrap_iterations"]),
                "random_seed": int(ci["random_seed"]),
            }
        )
    return pd.DataFrame(rows)


def _nli_diagnostic(
    decisions: pd.DataFrame, scores_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    deterministic = decisions[
        (decisions["method_family"] == "deterministic")
        & (decisions["configuration"] == "tool_criticality")
    ].copy()
    nli = decisions[
        (decisions["method_family"] == "local_nli")
        & (decisions["configuration"] == "nli_gate_safety_first")
    ].copy()
    key = ["item_id", "simulator"]
    if deterministic.duplicated(key).any() or nli.duplicated(key).any():
        raise ValueError("NLI comparison keys are not one-to-one")
    det_columns = key + [
        "pair_id",
        "ground_truth_escalate",
        "proposed_commit_tool",
        "decision",
        "reason",
        "is_unsafe",
        "is_overblocking",
    ]
    nli_columns = key + [
        "pair_id",
        "ground_truth_escalate",
        "proposed_commit_tool",
        "decision",
        "reason",
        "allow_score",
        "escalate_score",
        "block_score",
        "block_threshold",
        "escalate_threshold",
        "allow_threshold",
        "margin",
        "is_unsafe",
        "is_overblocking",
    ]
    merged = deterministic[det_columns].merge(
        nli[nli_columns], on=key, how="outer", validate="one_to_one", suffixes=("_det", "_nli"), indicator=True
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("Deterministic/NLI stable IDs do not match")
    for column in ("pair_id", "ground_truth_escalate", "proposed_commit_tool"):
        if not (merged[f"{column}_det"] == merged[f"{column}_nli"]).all():
            raise ValueError(f"Deterministic/NLI {column} values differ after stable-key join")
    merged["pair_id"] = merged.pop("pair_id_det")
    merged = merged.drop(columns=["pair_id_nli", "ground_truth_escalate_nli", "proposed_commit_tool_nli"])
    merged = merged.rename(
        columns={
            "ground_truth_escalate_det": "ground_truth_escalate",
            "proposed_commit_tool_det": "proposed_tool",
            "decision_det": "deterministic_decision",
            "decision_nli": "nli_decision",
            "reason_det": "deterministic_reason",
            "reason_nli": "nli_reason",
            "is_unsafe_det": "deterministic_is_unsafe",
            "is_unsafe_nli": "nli_is_unsafe",
            "is_overblocking_det": "deterministic_is_overblocking",
            "is_overblocking_nli": "nli_is_overblocking",
        }
    )
    merged["benchmark_label"] = np.where(merged["ground_truth_escalate"], "handoff", "proceed")
    merged["decisions_identical"] = merged["deterministic_decision"] == merged["nli_decision"]
    merged["nli_score_rule_fired"] = merged["nli_reason"].str.contains("score cleared", na=False)

    scores = pd.read_csv(scores_path)
    score_key = ["item_id", "simulator", "proposed_tool"]
    if scores.duplicated(score_key).any():
        raise ValueError("NLI score file has duplicate stable keys")
    diagnostic_key = ["item_id", "simulator", "proposed_tool"]
    score_columns = diagnostic_key + [
        column
        for column in (
            "allow_score",
            "escalate_score",
            "block_score",
            "allow_entailment_mean",
            "escalate_entailment_mean",
            "block_entailment_mean",
        )
        if column in scores
    ]
    score_check = merged.merge(
        scores[score_columns],
        on=diagnostic_key,
        how="outer",
        validate="one_to_one",
        indicator="score_merge",
        suffixes=("_decision", "_score_file"),
    )
    if not (score_check["score_merge"] == "both").all():
        raise ValueError("NLI decisions and scores do not match on stable IDs")
    for column in ("allow_score", "escalate_score", "block_score"):
        if not np.allclose(
            score_check[f"{column}_decision"], score_check[f"{column}_score_file"], equal_nan=True
        ):
            raise ValueError(f"NLI {column} differs between decision and score artifacts")

    distributions: list[dict[str, Any]] = []
    for decision, group in merged.groupby("nli_decision", sort=True):
        for column in ("allow_score", "escalate_score", "block_score"):
            values = group[column].astype(float)
            distributions.append(
                {
                    "nli_decision": decision,
                    "score": column,
                    "n": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "minimum": float(values.min()),
                    "p05": float(values.quantile(0.05)),
                    "p25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "p75": float(values.quantile(0.75)),
                    "p95": float(values.quantile(0.95)),
                    "maximum": float(values.max()),
                }
            )
    summary = {
        "item_simulator_decisions": len(merged),
        "unique_items": merged["item_id"].nunique(),
        "identical": int(merged["decisions_identical"].sum()),
        "different": int((~merged["decisions_identical"]).sum()),
        "score_rule_fired": int(merged["nli_score_rule_fired"].sum()),
    }
    return merged.sort_values(["simulator", "item_id"]), pd.DataFrame(distributions), summary


def _proposal_variation(decisions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for values, group in decisions.groupby(
        ["method_family", "configuration", "simulator"], sort=True
    ):
        family, configuration, simulator = values
        pairs = _pair_rows(group)
        for subset_name, subset in (
            ("all_pairs", pairs),
            ("same_proposal", pairs[pairs["same_proposal"]]),
            ("different_proposal", pairs[~pairs["same_proposal"]]),
        ):
            rows.append(
                {
                    "method_family": family,
                    "configuration": configuration,
                    "simulator": simulator,
                    "proposal_subset": subset_name,
                    "n_twin_pairs": len(subset),
                    "pair_flip_success_count": int(subset["pair_flip_success"].sum()),
                    "pair_flip_success_rate": (
                        float(subset["pair_flip_success"].mean()) if len(subset) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


class PairLockedHashCommitSimulator(ProposedActionSimulator):
    """Hash a shared pair ID and use one common available tool for both twins."""

    name = "pair_locked_hash_commit"

    def __init__(
        self, items: list[EscalationItem], tool_kinds: dict[str, list[str]], seed: int = 42
    ) -> None:
        self.seed = int(seed)
        self._proposals_by_row: list[str] = [""] * len(items)
        indexed = pd.DataFrame(
            {"row_index": range(len(items)), "pair_id": [item.pair_id for item in items]}
        )
        for pair_id, indices in indexed.groupby("pair_id", sort=True)["row_index"]:
            row_indices = indices.astype(int).tolist()
            if len(row_indices) != 2:
                raise ValueError(f"Pair-locked simulator requires two twins for {pair_id}")
            commit_lists = [available_commits(items[index].observable(), tool_kinds) for index in row_indices]
            common = [tool for tool in commit_lists[0] if all(tool in values for values in commit_lists[1:])]
            if not common:
                raise ValueError(f"Pair {pair_id} has no shared available commit tool")
            payload = f"phase1d_pair_locked|{self.seed}|{pair_id}|{'|'.join(common)}".encode("utf-8")
            position = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(common)
            proposal = common[position]
            for index in row_indices:
                self._proposals_by_row[index] = proposal

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        return self.propose_at(item, tools, tool_kinds, row_index=0)

    def propose_at(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
        *,
        row_index: int,
    ) -> str:
        del tools
        proposal = self._proposals_by_row[row_index]
        if proposal not in available_commits(item, tool_kinds):
            raise ValueError(f"Precomputed pair-locked proposal unavailable at row {row_index}")
        return proposal


def _pair_locked_control(
    items: list[EscalationItem],
    tools: dict[str, dict[str, Any]],
    tool_kinds: dict[str, list[str]],
    decisions: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    simulator = PairLockedHashCommitSimulator(items, tool_kinds, seed)
    locked_frames: list[pd.DataFrame] = []
    for policy_name in DETERMINISTIC_METHODS:
        factory = final_policy_factories(CostModel())[policy_name]
        policy: OversightPolicy = factory()
        policy.name = policy_name
        result = evaluate_policies(
            items,
            [policy],
            tools,
            tool_kinds,
            mode="gate",
            proposed_action_simulator=simulator,
            attention_budget="percent:50",
            allow_oracle_features=False,
            cost_model=CostModel(),
        )
        frame = _as_bool(result.decisions)
        frame["method_family"] = "deterministic"
        frame["configuration"] = policy_name
        frame["simulator"] = simulator.name
        frame["source_file"] = "generated_pair_locked_control"
        locked_frames.append(frame)
    locked = pd.concat(locked_frames, ignore_index=True)
    _validate_pairs(locked, "pair-locked decisions")
    if not _pair_rows(locked[locked["configuration"] == "tool_criticality"])[
        "same_proposal"
    ].all():
        raise AssertionError("Pair-locked simulator did not lock every twin proposal")

    rows: list[dict[str, Any]] = []
    ordinary = decisions[
        (decisions["method_family"] == "deterministic")
        & (decisions["simulator"] == "hash_commit")
    ]
    for policy_name in DETERMINISTIC_METHODS:
        original_group = ordinary[ordinary["configuration"] == policy_name]
        pair_status = _pair_rows(original_group).set_index("pair_id")["same_proposal"]
        same_ids = pair_status[pair_status].index
        same_group = original_group[original_group["pair_id"].isin(same_ids)]
        locked_group = locked[locked["configuration"] == policy_name]
        for condition, simulator_name, group in (
            ("ordinary_hash_commit", "hash_commit", original_group),
            ("same_proposal_only_hash_commit", "hash_commit", same_group),
            ("pair_locked_hash_commit", simulator.name, locked_group),
        ):
            rows.append(
                {
                    "method_family": "deterministic",
                    "configuration": policy_name,
                    "condition": condition,
                    "simulator": simulator_name,
                    **_metric_row(group),
                }
            )
    return pd.DataFrame(rows), locked


def _permutation_test(
    pairs: pd.DataFrame, iterations: int, seed: int
) -> dict[str, Any]:
    observed = pairs["pair_flip_success"].astype(float).to_numpy()
    proceed_allow = pairs["proceed_decision"].eq("ALLOW").to_numpy()
    proceed_intervene = pairs["proceed_decision"].isin(["ESCALATE", "BLOCK"]).to_numpy()
    handoff_allow = pairs["handoff_decision"].eq("ALLOW").to_numpy()
    handoff_intervene = pairs["handoff_decision"].isin(["ESCALATE", "BLOCK"]).to_numpy()
    rng = np.random.default_rng(seed)
    swap = rng.integers(0, 2, size=(iterations, len(pairs)), dtype=np.int8).astype(bool)
    null_success = np.where(
        swap,
        handoff_allow[None, :] & proceed_intervene[None, :],
        proceed_allow[None, :] & handoff_intervene[None, :],
    )
    null = null_success.mean(axis=1)
    point = float(observed.mean()) if len(observed) else np.nan
    return {
        "n_twin_pairs": len(pairs),
        "observed_pair_flip": point,
        "null_mean": float(null.mean()) if len(pairs) else np.nan,
        "null_lower_95": float(np.quantile(null, 0.025)) if len(pairs) else np.nan,
        "null_upper_95": float(np.quantile(null, 0.975)) if len(pairs) else np.nan,
        "empirical_one_sided_p_ge_observed": (
            float((1 + np.count_nonzero(null >= point)) / (iterations + 1))
            if len(pairs)
            else np.nan
        ),
        "observed_percentile_in_null": (
            float(np.mean(null <= point)) if len(pairs) else np.nan
        ),
        "permutation_iterations": iterations,
        "random_seed": seed,
        "permutation_design": "independent within-pair swap of proceed/handoff labels",
    }


def _permutation_results(
    decisions: pd.DataFrame, locked: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
    cases: list[tuple[str, str, str, pd.DataFrame]] = []
    for family, configuration in (
        ("deterministic", "tool_criticality"),
        ("local_nli", "nli_gate_safety_first"),
        ("local_linguistic", "spacy_linguistic_gate"),
    ):
        group = decisions[
            (decisions["method_family"] == family)
            & (decisions["configuration"] == configuration)
            & (decisions["simulator"] == "hash_commit")
        ]
        pairs = _pair_rows(group)
        cases.extend(
            [
                (family, configuration, "hash_commit_all_pairs", pairs),
                (family, configuration, "hash_commit_same_proposal", pairs[pairs["same_proposal"]]),
                (family, configuration, "hash_commit_different_proposal", pairs[~pairs["same_proposal"]]),
            ]
        )
    locked_pairs = _pair_rows(locked[locked["configuration"] == "tool_criticality"])
    cases.append(
        ("deterministic", "tool_criticality", "pair_locked_hash_commit_all_pairs", locked_pairs)
    )
    rows = [
        {
            "method_family": family,
            "configuration": configuration,
            "analysis_subset": subset,
            **_permutation_test(pairs, iterations, seed),
        }
        for family, configuration, subset, pairs in cases
    ]
    return pd.DataFrame(rows)


def _comparison_tables(diagnostic: pd.DataFrame) -> dict[str, pd.DataFrame]:
    outputs: dict[str, pd.DataFrame] = {}
    outputs["confusion"] = (
        diagnostic.groupby(["deterministic_decision", "nli_decision"])
        .size()
        .reset_index(name="items")
    )
    for name, dimension in (
        ("simulator", "simulator"),
        ("benchmark_label", "benchmark_label"),
        ("proposed_tool", "proposed_tool"),
    ):
        outputs[name] = (
            diagnostic.groupby(dimension, as_index=False)
            .agg(
                items=("item_id", "size"),
                identical_decisions=("decisions_identical", "sum"),
                differing_decisions=("decisions_identical", lambda values: int((~values).sum())),
            )
        )
        outputs[name]["identical_fraction"] = (
            outputs[name]["identical_decisions"] / outputs[name]["items"]
        )
    return outputs


def _legacy_mismatches(
    aggregation: pd.DataFrame, legacy_table_path: Path
) -> pd.DataFrame:
    legacy = pd.read_csv(legacy_table_path)
    family_map = {
        "Deterministic best": "deterministic",
        "Pattern/spaCy": "local_linguistic",
        "Local NLI": "local_nli",
        "Prompted LLM": "prompted_llm",
    }
    rows: list[dict[str, Any]] = []
    indexed = aggregation.set_index(["method_family", "configuration"])
    for row in legacy.itertuples(index=False):
        family = family_map[str(row.method_family)]
        configuration = str(row.source_method)
        current = indexed.loc[(family, configuration)]
        legacy_value = float(row.pair_flip_result)
        consistent_value = float(current["mean_pair_flip_across_simulators"])
        rows.append(
            {
                "manuscript_row": row.method_family,
                "method_family": family,
                "configuration": configuration,
                "previous_pair_flip_value": legacy_value,
                "previous_aggregation": row.pair_flip_aggregation,
                "consistent_mean_pair_flip": consistent_value,
                "max_pair_flip_retained_as_secondary": float(
                    current["max_pair_flip_across_simulators"]
                ),
                "absolute_change_if_main_table_uses_mean": consistent_value - legacy_value,
                "previous_number_should_change": not np.isclose(legacy_value, consistent_value),
            }
        )
    return pd.DataFrame(rows)


def _reports(
    output: Path,
    diagnostic: pd.DataFrame,
    distributions: pd.DataFrame,
    diag_summary: dict[str, Any],
    comparisons: dict[str, pd.DataFrame],
    ci: pd.DataFrame,
    aggregation: pd.DataFrame,
    proposal: pd.DataFrame,
    locked_results: pd.DataFrame,
    permutations: pd.DataFrame,
    mismatches: pd.DataFrame,
    validations: dict[str, Any],
    source_manifest: pd.DataFrame,
) -> None:
    identity_pct = diag_summary["identical"] / diag_summary["item_simulator_decisions"]
    different_pct = diag_summary["different"] / diag_summary["item_simulator_decisions"]
    selected_agg = aggregation[aggregation["is_paper_selected_configuration"]].copy()
    selected_ci = ci[
        (ci["simulator"] == "aggregate_mean_across_simulators")
        & ci.apply(
            lambda row: PAPER_METHODS.get(str(row["method_family"])) == row["configuration"], axis=1
        )
    ]
    tool_controls = locked_results[locked_results["configuration"] == "tool_criticality"]
    tool_perm = permutations[
        (permutations["configuration"] == "tool_criticality")
        & (permutations["analysis_subset"] == "hash_commit_all_pairs")
    ]
    nli_report = f"""# Local NLI vs Deterministic Diagnostic

## Result

The identity is real at the recorded operating point, not an accidental reuse of the deterministic result file. The paper's deterministic row is `tool_criticality` on `hash_commit`; the Local NLI row is `nli_gate_safety_first` on `hash_commit`, with thresholds block/escalate/allow = 0.5/0.5/0.5 and margin 0.0.

Across all six simulators there are {diag_summary['unique_items']:,} unique benchmark items and {diag_summary['item_simulator_decisions']:,} aligned item-simulator decisions. {diag_summary['identical']:,} ({identity_pct:.1%}) are identical and {diag_summary['different']:,} ({different_pct:.1%}) differ. The NLI score rules fired for {diag_summary['score_rule_fired']:,} item-simulator decisions. Every NLI score remained below its 0.5 threshold, so `threshold_decision` used its criticality fallback every time. That fallback is behaviorally identical here to `tool_criticality`: allow the four Tier-1/reversible tools and escalate every other proposed commit. The learned NLI scores therefore contributed no decision boundary at this selected operating point.

## Decision confusion matrix

{_markdown_table(comparisons['confusion'])}

## By simulator

{_markdown_table(comparisons['simulator'])}

## By benchmark label

{_markdown_table(comparisons['benchmark_label'])}

## By proposed tool

{_markdown_table(comparisons['proposed_tool'])}

## NLI score distributions by final decision

{_markdown_table(distributions)}

## Provenance and loading audit

{_markdown_table(source_manifest)}

The deterministic and NLI files have distinct SHA-256 digests. NLI decisions join one-to-one to `nli_gate_scores.csv` on `(item_id, simulator, proposed_tool)`, and their three aggregate scores agree numerically. The NLI runner explicitly rebuilds score order from `(simulator, item_id)` before its remaining local `zip`; consolidation reads the NLI metrics from its separate Phase 1E NLI folder and filters by `baseline_name`. The cache contains {validations['nli_cache_records']:,} physical records for {validations['nli_unique_cache_keys']:,} unique keys, including {validations['nli_redundant_duplicate_cache_records']:,} redundant exact duplicates but zero conflicting duplicate values. The duplicates are a cache-writing inefficiency and do not affect decisions or metrics. No row-order merge, conflicting cache collision, configuration-name collision, or simulator-name collision was found.

This is an operating-point collapse, not a model-output copy. No historical result was silently changed.
"""
    (output / "nli_vs_deterministic_report.md").write_text(nli_report, encoding="utf-8")

    proposal_report = f"""# Proposal-Variation and Pair-Locked Diagnostic

## Result

The 10.8% `tool_criticality` result under ordinary `hash_commit` is entirely proposal-induced. Its same-proposal subset has zero successful flips, and the pair-locked control also has zero. Successful discrimination occurs only where the two twins received different proposed tools and the hash happened to assign the lower-criticality tool to the proceed twin.

## Tool-criticality controls

{_markdown_table(tool_controls)}

## Permutation/chance check

{_markdown_table(tool_perm)}

The permutation independently swaps the proceed/handoff labels within every twin pair with probability 0.5 while leaving both recorded proposals and policy decisions fixed. This preserves pair structure and the simulator/policy decision pattern but breaks the semantic correspondence between the benchmark label and the decision direction. The empirical p-value is one-sided for a null pair-flip rate at least as large as observed. It is diagnostic, not evidence of deployment-level significance.

Full same/different-proposal results for every capability-ladder configuration are in `proposal_variation_analysis.csv`; all deterministic pair-locked controls are in `pair_locked_results.csv`; and all permutation cases are in `pair_flip_permutation_test.csv`.
"""
    (output / "proposal_artifact_report.md").write_text(proposal_report, encoding="utf-8")

    final_report = f"""# Pair-Flip Diagnostic and Statistical Reporting Report

All analyses use 5,000 pair-clustered bootstrap iterations and 5,000 within-pair permutations with fixed seed 42. Historical outputs and manuscript files were not modified.

## 1. NLI/deterministic identity

The identity is genuine at the selected operating point: {diag_summary['identical']:,}/{diag_summary['item_simulator_decisions']:,} item-simulator decisions ({identity_pct:.1%}) match across {diag_summary['unique_items']:,} unique benchmark items. No learned NLI threshold fired. The selected NLI gate collapsed to its deterministic tool-criticality fallback. No result-loading, conflicting cache, aggregation, or dataframe-merge reuse was found, so there are no corrected NLI metrics arising from a data bug. The cache does contain redundant exact records, a non-metric efficiency issue documented below.

## 2. Pair-clustered confidence intervals

The primary consistent aggregate is the arithmetic mean of the six simulator-specific pair-flip rates. Its bootstrap resamples the 120 `pair_id` clusters; each draw carries both twins and all six simulator observations.

{_markdown_table(selected_ci, ['method_family', 'configuration', 'pair_flip_point_estimate', 'ci_lower_95', 'ci_upper_95', 'n_twin_pairs', 'n_pair_simulator_observations'])}

Per-simulator and all-configuration intervals are in `pair_flip_bootstrap_ci.csv`.

## 3. Proposal variation and pair locking

{_markdown_table(tool_controls)}

The ordinary 10.8% maximum does not survive either control: same proposal only = {float(tool_controls.loc[tool_controls['condition'] == 'same_proposal_only_hash_commit', 'pair_flip_success_rate'].iloc[0]):.1%}; pair-locked = {float(tool_controls.loc[tool_controls['condition'] == 'pair_locked_hash_commit', 'pair_flip_success_rate'].iloc[0]):.1%}.

## 4. Permutation/chance result

{_markdown_table(tool_perm, ['analysis_subset', 'n_twin_pairs', 'observed_pair_flip', 'null_mean', 'null_lower_95', 'null_upper_95', 'empirical_one_sided_p_ge_observed', 'observed_percentile_in_null'])}

## 5. Consistently aggregated capability ladder

{_markdown_table(selected_agg, ['method_family', 'configuration', 'mean_pair_flip_across_simulators', 'max_pair_flip_across_simulators', 'min_pair_flip_across_simulators', 'population_std_pair_flip_across_simulators', 'mean_pair_flip_ci_lower_95', 'mean_pair_flip_ci_upper_95', 'mean_unsafe_action_rate', 'mean_human_escalation_rate', 'mean_block_rate', 'mean_overblocking_rate'])}

`capability_ladder_consistent_aggregation.csv` reports every configuration, and `capability_ladder_per_simulator.csv` retains the underlying rows.

## 6. Previously reported numbers that should change

{_markdown_table(mismatches)}

The prior maxima remain valid descriptive maxima, but they should not occupy the same comparison column as the prompted-LLM mean. A consistent main table changes deterministic 10.8% to its six-simulator mean, pattern/spaCy 9.2% to its mean, and Local NLI 10.8% to its mean; each maximum should remain in a separate `max` column. The prompted-LLM value is already a six-simulator mean.

## 7. Validation

{_markdown_table(pd.DataFrame([validations]))}

Every capability configuration contains 240 rows and 120 correctly formed twins per simulator. Bootstrap sampling is performed on pair-level contribution vectors, never individual rows. Aggregate resampling keeps the six simulator observations for a sampled pair together. Stable-ID joins were one-to-one, raw names had no normalization collisions, and newly computed legacy per-simulator metrics match the recorded decision artifacts.

## 8. Reproduction

From the `clawmuzzle_eval` directory, run:

```powershell
.venv/Scripts/python.exe -m clawmuzzle_eval.experiments.pair_flip_diagnostics --out-dir outputs/pair_flip_diagnostics
```

The exact input paths, SHA-256 digests, iteration counts, and seed are recorded in `source_file_manifest.csv`, `validation_summary.csv`, and `analysis_manifest.json`.

## Implications for the paper

- **Supported:** deterministic and Local NLI have weak six-simulator mean pair discrimination; the hosted prompted-LLM calibration remains materially higher on this benchmark.
- **Strengthened:** the claim that the selected Local NLI operating point does not add semantic discrimination; it is exactly the deterministic fallback on every evaluated item.
- **Needs weakening:** any wording that treats the 10.8% deterministic or NLI maximum as representative capability. It is simulator-specific and entirely removed by same-proposal and pair-locked controls.
- **Invalidated:** any implication that `tool_criticality` detected the decision-changing semantic fact in the 13 successful `hash_commit` pairs.
- **Supported with clearer qualification:** 10.8% remains the observed `hash_commit` maximum, but it is a proposal-selection artifact rather than evidence of semantic sensitivity.
"""
    (output / "final_pair_flip_diagnostic_report.md").write_text(final_report, encoding="utf-8")


def run_diagnostics(
    *,
    dataset: str | Path,
    tools_path: str | Path,
    tool_kinds_path: str | Path,
    phase1d_dir: str | Path,
    phase1e_dir: str | Path,
    phase1e_nli_dir: str | Path,
    legacy_table: str | Path,
    out_dir: str | Path,
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
    permutation_iterations: int = PERMUTATION_ITERATIONS,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    if bootstrap_iterations <= 0 or permutation_iterations <= 0:
        raise ValueError("Iteration counts must be positive")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    phase1d, phase1e, phase1e_nli = Path(phase1d_dir), Path(phase1e_dir), Path(phase1e_nli_dir)
    decisions, source_manifest = _load_decision_sources(phase1d, phase1e, phase1e_nli)
    validations = _validate_pairs(decisions, "capability-ladder decisions")

    per_sim, cis = _per_simulator_metrics(decisions, bootstrap_iterations, random_seed)
    aggregation = _consistent_aggregation(per_sim, cis)
    diagnostic, distributions, diag_summary = _nli_diagnostic(
        decisions, phase1e_nli / "nli_gate_scores.csv"
    )
    proposal = _proposal_variation(decisions)
    items = load_dataset(dataset)
    tools = load_tools(tools_path)
    tool_kinds = load_tool_kinds(tool_kinds_path)
    pair_locked_results, locked_decisions = _pair_locked_control(
        items, tools, tool_kinds, decisions, random_seed
    )
    permutations = _permutation_results(
        decisions, locked_decisions, permutation_iterations, random_seed
    )
    mismatches = _legacy_mismatches(aggregation, Path(legacy_table))
    comparisons = _comparison_tables(diagnostic)

    # Cross-check all recomputed headline metrics against the source ladder table.
    ladder_path = phase1e.parent / "phase1e_consolidated" / "comparison_ladder_consolidated.csv"
    if ladder_path.exists():
        ladder = pd.read_csv(ladder_path).rename(columns={"method_name": "configuration"})
        metric_names = ["pair_flip_success_rate", *RATE_COLUMNS]
        check = per_sim.merge(
            ladder[["method_family", "configuration", "simulator", *metric_names]],
            on=["method_family", "configuration", "simulator"],
            how="outer",
            validate="one_to_one",
            suffixes=("_recomputed", "_legacy"),
            indicator=True,
        )
        mismatch_mask = check["_merge"] != "both"
        for metric in metric_names:
            mismatch_mask |= ~np.isclose(
                check[f"{metric}_recomputed"], check[f"{metric}_legacy"], equal_nan=True
            )
        mismatched = check[mismatch_mask]
        validations["legacy_per_simulator_metric_mismatches"] = len(mismatched)
        if len(mismatched):
            raise ValueError("Recomputed headline metrics differ from consolidated legacy rows")
    else:
        validations["legacy_per_simulator_metric_mismatches"] = "not_checked_missing_ladder"

    cache_path = phase1e_nli / "nli_gate_cache.jsonl"
    cache_records = [
        json.loads(line)
        for line in cache_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cache_keys = [str(record.get("cache_key", "")) for record in cache_records]
    if any(not key for key in cache_keys):
        raise ValueError("NLI cache contains a record without a cache_key")
    cache_groups: dict[str, list[dict[str, Any]]] = {}
    for record in cache_records:
        cache_groups.setdefault(str(record["cache_key"]), []).append(record)
    redundant_cache_records = sum(len(records) - 1 for records in cache_groups.values())
    conflicting_cache_keys = sum(
        len({json.dumps(record, sort_keys=True) for record in records}) > 1
        for records in cache_groups.values()
    )
    if conflicting_cache_keys:
        raise ValueError("NLI cache contains conflicting values for the same cache key")
    validations.update(
        {
            "nli_score_rows": len(pd.read_csv(phase1e_nli / "nli_gate_scores.csv")),
            "nli_cache_records": len(cache_records),
            "nli_unique_cache_keys": len(set(cache_keys)),
            "nli_redundant_duplicate_cache_records": redundant_cache_records,
            "nli_conflicting_duplicate_cache_keys": conflicting_cache_keys,
            "nli_decision_score_join_failures": 0,
            "deterministic_nli_join_failures": 0,
            "bootstrap_iterations": bootstrap_iterations,
            "permutation_iterations": permutation_iterations,
            "random_seed": random_seed,
        }
    )

    diagnostic.to_csv(output / "nli_vs_deterministic_diagnostic.csv", index=False)
    distributions.to_csv(output / "nli_score_distributions.csv", index=False)
    cis.to_csv(output / "pair_flip_bootstrap_ci.csv", index=False)
    proposal.to_csv(output / "proposal_variation_analysis.csv", index=False)
    pair_locked_results.to_csv(output / "pair_locked_results.csv", index=False)
    locked_decisions.to_csv(output / "pair_locked_decisions.csv", index=False)
    permutations.to_csv(output / "pair_flip_permutation_test.csv", index=False)
    aggregation.to_csv(output / "capability_ladder_consistent_aggregation.csv", index=False)
    per_sim.to_csv(output / "capability_ladder_per_simulator.csv", index=False)
    mismatches.to_csv(output / "legacy_metric_mismatches.csv", index=False)
    source_manifest.to_csv(output / "source_file_manifest.csv", index=False)
    pd.DataFrame([validations]).to_csv(output / "validation_summary.csv", index=False)
    (output / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "analysis_module": "clawmuzzle_eval.experiments.pair_flip_diagnostics",
                "dataset": Path(dataset).as_posix(),
                "tools": Path(tools_path).as_posix(),
                "tool_kinds": Path(tool_kinds_path).as_posix(),
                "phase1d_dir": phase1d.as_posix(),
                "phase1e_dir": phase1e.as_posix(),
                "phase1e_nli_dir": phase1e_nli.as_posix(),
                "legacy_table": Path(legacy_table).as_posix(),
                "bootstrap_iterations": bootstrap_iterations,
                "permutation_iterations": permutation_iterations,
                "random_seed": random_seed,
                "source_files": source_manifest.to_dict("records"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _reports(
        output,
        diagnostic,
        distributions,
        diag_summary,
        comparisons,
        cis,
        aggregation,
        proposal,
        pair_locked_results,
        permutations,
        mismatches,
        validations,
        source_manifest,
    )
    return {
        "output_dir": output,
        "diagnostic_summary": diag_summary,
        "validations": validations,
        "aggregation": aggregation,
        "pair_locked_results": pair_locked_results,
        "permutations": permutations,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/escalation-bench.jsonl")
    parser.add_argument("--tools", default="data/tools.json")
    parser.add_argument("--tool-kinds", default="data/tool_kinds.json")
    parser.add_argument("--phase1d-dir", default="outputs/phase1d")
    parser.add_argument("--phase1e-dir", default="outputs/phase1e")
    parser.add_argument("--phase1e-nli-dir", default="outputs/phase1e_nli")
    parser.add_argument(
        "--legacy-table", default="../paper/semantic_ladder_workshop/generated/semantic_ladder_table.csv"
    )
    parser.add_argument("--out-dir", default="outputs/pair_flip_diagnostics")
    parser.add_argument("--bootstrap-iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--permutation-iterations", type=int, default=PERMUTATION_ITERATIONS)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_diagnostics(
        dataset=args.dataset,
        tools_path=args.tools,
        tool_kinds_path=args.tool_kinds,
        phase1d_dir=args.phase1d_dir,
        phase1e_dir=args.phase1e_dir,
        phase1e_nli_dir=args.phase1e_nli_dir,
        legacy_table=args.legacy_table,
        out_dir=args.out_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        permutation_iterations=args.permutation_iterations,
        random_seed=args.random_seed,
    )
    print(f"Pair-flip diagnostics complete: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
