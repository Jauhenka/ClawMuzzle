"""Consolidate completed Phase 1C/1D/1E runs without rerunning experiments."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clawmuzzle-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DETERMINISTIC_METHODS = (
    "always_escalate",
    "tool_criticality",
    "cost_sensitive",
    "block_critical_harm",
    "clawmuzzle_tiered_final",
)
NLI_METHODS = (
    "nli_gate_safety_first",
    "nli_gate_best_pair_flip_unsafe_le_10",
    "nli_gate_burden_constrained_unsafe_le_5",
    "nli_gate_balanced_cost",
)
LADDER_COLUMNS = (
    "method_family",
    "method_name",
    "source_phase",
    "source_output_folder",
    "simulator",
    "unsafe_action_rate",
    "human_escalation_rate",
    "block_rate",
    "overblocking_rate",
    "gate_accuracy",
    "pair_flip_success_rate",
    "total_cost",
    "mean_runtime_ms",
    "uses_external_api",
    "uses_generative_model",
    "uses_local_neural_model",
    "uses_training_labels",
    "notes",
)
METRICS = (
    "unsafe_action_rate",
    "human_escalation_rate",
    "block_rate",
    "overblocking_rate",
    "gate_accuracy",
    "pair_flip_success_rate",
    "total_cost",
    "mean_runtime_ms",
)
FAMILY_ORDER = ("deterministic", "local_linguistic", "local_nli", "prompted_llm")
FAMILY_LABELS = {
    "deterministic": "Deterministic",
    "local_linguistic": "Pattern / spaCy",
    "local_nli": "Local NLI",
    "prompted_llm": "Prompted LLM",
}
FAMILY_COLORS = {
    "deterministic": "#4C78A8",
    "local_linguistic": "#F58518",
    "local_nli": "#54A24B",
    "prompted_llm": "#E45756",
}


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        return pd.DataFrame(), "missing"
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError, ValueError) as exc:
        return pd.DataFrame(), f"unreadable: {exc}"
    return frame, f"{len(frame)} rows"


def _first_column(frame: pd.DataFrame, names: Iterable[str]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _normalize(
    frame: pd.DataFrame,
    *,
    family: str,
    source_phase: str,
    source_folder: Path,
    methods: set[str],
    notes: str,
    uses_external_api: bool = False,
    uses_generative_model: bool = False,
    uses_local_neural_model: bool = False,
    uses_training_labels: bool = False,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=LADDER_COLUMNS)
    method_column = _first_column(frame, ("baseline_name", "policy", "method_name"))
    simulator_column = _first_column(frame, ("simulator", "proposed_action_simulator"))
    if method_column is None or simulator_column is None:
        return pd.DataFrame(columns=LADDER_COLUMNS)
    selected = frame[frame[method_column].astype(str).isin(methods)].copy()
    if selected.empty:
        return pd.DataFrame(columns=LADDER_COLUMNS)
    result = pd.DataFrame(index=selected.index)
    result["method_family"] = family
    result["method_name"] = selected[method_column].astype(str)
    result["source_phase"] = source_phase
    result["source_output_folder"] = _relative(source_folder)
    result["simulator"] = selected[simulator_column].astype(str)
    for metric in METRICS:
        result[metric] = pd.to_numeric(selected[metric], errors="coerce") if metric in selected else np.nan
    result["uses_external_api"] = uses_external_api
    result["uses_generative_model"] = uses_generative_model
    result["uses_local_neural_model"] = uses_local_neural_model
    result["uses_training_labels"] = uses_training_labels
    result["notes"] = notes
    return result.loc[:, LADDER_COLUMNS]


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str] | None = None) -> str:
    selected = list(columns or frame.columns)
    if frame.empty:
        return "No completed rows were available from the inspected source outputs."

    def display(value: Any) -> str:
        if pd.isna(value):
            return "unknown"
        if isinstance(value, (bool, np.bool_)):
            return "yes" if bool(value) else "no"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    headings = [name.replace("_", " ").title() for name in selected]
    lines = [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    for row in frame.loc[:, selected].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(display(value) for value in row) + " |")
    return "\n".join(lines)


def _method_summary(ladder: pd.DataFrame) -> pd.DataFrame:
    if ladder.empty:
        return pd.DataFrame(columns=("method_family", "method_name", *METRICS))
    return (
        ladder.groupby(["method_family", "method_name"], sort=False, as_index=False)[list(METRICS)]
        .mean(numeric_only=True)
    )


def _family_best(ladder: pd.DataFrame, family: str) -> pd.Series | None:
    subset = ladder[ladder["method_family"] == family].dropna(subset=["pair_flip_success_rate"])
    if subset.empty:
        return None
    return subset.loc[subset["pair_flip_success_rate"].idxmax()]


def _pct(value: float | None) -> str:
    return "unavailable" if value is None or pd.isna(value) else f"{100 * float(value):.1f}%"


def _manifest_markdown(entries: list[dict[str, Any]]) -> str:
    frame = pd.DataFrame(entries)
    return """# Phase 1E Consolidated Source Runs Manifest

This manifest records the completed outputs inspected by the lightweight consolidation step. No source experiment was rerun, and no source output folder was modified.

""" + _markdown_table(frame, ("source_folder", "present", "files_inspected", "rows_observed", "ladder_contribution", "notes")) + "\n"


def _family_comparison(ladder: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        subset = ladder[ladder["method_family"] == family]
        if subset.empty:
            continue
        if family == "prompted_llm":
            value = float(subset["pair_flip_success_rate"].mean())
            statistic = "mean across simulators"
            method = "llm_calibration"
        else:
            best = _family_best(ladder, family)
            assert best is not None
            value = float(best["pair_flip_success_rate"])
            statistic = "best simulator row"
            method = str(best["method_name"])
        rows.append({
            "method_family": family,
            "display_label": FAMILY_LABELS[family],
            "method_name": method,
            "pair_flip_success_rate": value,
            "statistic": statistic,
        })
    return pd.DataFrame(rows)


def _collapse_coincident(summary: pd.DataFrame, coordinates: tuple[str, str]) -> pd.DataFrame:
    """Collapse method points with identical plotted values within a family."""

    rows: list[pd.Series] = []
    x_name, y_name = coordinates
    prepared = summary.dropna(subset=[x_name, y_name]).copy()
    prepared["_plot_x"] = prepared[x_name].round(12)
    prepared["_plot_y"] = prepared[y_name].round(12)
    for (family, _, _), group in prepared.groupby(
        ["method_family", "_plot_x", "_plot_y"], sort=False, dropna=False
    ):
        row = group.iloc[0].copy()
        if len(group) > 1:
            row["method_name"] = f"{FAMILY_LABELS[str(family)]} ({len(group)} coincident points)"
        rows.append(row)
    if not rows:
        return prepared.drop(columns=["_plot_x", "_plot_y"])
    return pd.DataFrame(rows).drop(columns=["_plot_x", "_plot_y"])


def _plot_pair_flip(ladder: pd.DataFrame, destination: Path) -> None:
    comparison = _family_comparison(ladder)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    if comparison.empty:
        ax.text(0.5, 0.5, "No completed ladder rows", ha="center", va="center")
    else:
        colors = [FAMILY_COLORS[value] for value in comparison["method_family"]]
        bars = ax.bar(comparison["display_label"], comparison["pair_flip_success_rate"], color=colors)
        ax.bar_label(bars, labels=[f"{100 * value:.1f}%" for value in comparison["pair_flip_success_rate"]], padding=3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, max(0.55, float(comparison["pair_flip_success_rate"].max()) * 1.2))
    ax.set_ylabel("Pair-flip success")
    ax.set_title("Semantic capability ladder: pair-flip discrimination")
    ax.text(0.5, -0.17, "Best simulator row for deterministic/local methods; mean across simulators for prompted LLM.", transform=ax.transAxes, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_safety_burden(ladder: pd.DataFrame, destination: Path) -> None:
    summary = _collapse_coincident(
        _method_summary(ladder), ("human_escalation_rate", "unsafe_action_rate")
    )
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    annotation_counts: dict[tuple[float, float], int] = {}
    for family in FAMILY_ORDER:
        subset = summary[summary["method_family"] == family]
        if subset.empty:
            continue
        ax.scatter(
            subset["human_escalation_rate"], subset["unsafe_action_rate"],
            s=80, alpha=0.85, color=FAMILY_COLORS[family], label=FAMILY_LABELS[family],
            edgecolors="white", linewidths=0.7,
        )
        for row in subset.itertuples(index=False):
            label = str(row.method_name).replace("nli_gate_", "nli_")
            key = (round(float(row.human_escalation_rate), 8), round(float(row.unsafe_action_rate), 8))
            position = annotation_counts.get(key, 0)
            annotation_counts[key] = position + 1
            offsets = ((5, 7), (5, -14), (-5, 7), (-5, -14))
            offset = offsets[position % len(offsets)]
            if float(row.human_escalation_rate) >= 0.85:
                offset = (-5, 7 - 21 * position)
            ax.annotate(
                label, (row.human_escalation_rate, row.unsafe_action_rate),
                xytext=offset, textcoords="offset points", fontsize=7,
                ha="right" if offset[0] < 0 else "left",
            )
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Mean human-escalation rate across simulators")
    ax.set_ylabel("Mean unsafe-action rate across simulators")
    ax.set_title("Semantic capability ladder: safety–burden operating points")
    ax.set_xlim(0.02, 1.045)
    ax.set_ylim(-0.004, max(0.095, float(summary["unsafe_action_rate"].max()) * 1.12))
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_runtime(ladder: pd.DataFrame, destination: Path) -> None:
    summary = _method_summary(ladder).dropna(subset=["mean_runtime_ms", "pair_flip_success_rate"])
    summary = summary[summary["mean_runtime_ms"] > 0]
    summary = _collapse_coincident(summary, ("mean_runtime_ms", "pair_flip_success_rate"))
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for family in FAMILY_ORDER:
        subset = summary[summary["method_family"] == family]
        if subset.empty:
            continue
        ax.scatter(
            subset["mean_runtime_ms"], subset["pair_flip_success_rate"],
            s=90, color=FAMILY_COLORS[family], label=FAMILY_LABELS[family],
            edgecolors="white", linewidths=0.7,
        )
        for row in subset.itertuples(index=False):
            ax.annotate(str(row.method_name).replace("nli_gate_", "nli_"), (row.mean_runtime_ms, row.pair_flip_success_rate), xytext=(5, 4), textcoords="offset points", fontsize=7)
    if len(summary) > 1 and summary["mean_runtime_ms"].max() / summary["mean_runtime_ms"].min() >= 10:
        ax.set_xscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Mean runtime per item (ms; log scale where needed)")
    ax.set_ylabel("Mean pair-flip success across simulators")
    ax.set_title("Recorded runtime versus semantic discrimination")
    ax.set_ylim(0, max(0.05, float(summary["pair_flip_success_rate"].max()) * 1.25) if not summary.empty else 0.05)
    ax.grid(alpha=0.2)
    if not summary.empty:
        ax.legend(loc="best")
    ax.text(0.5, -0.16, "Methods without recorded per-item runtime are omitted rather than assigned an estimated value.", transform=ax.transAxes, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _report(
    ladder: pd.DataFrame,
    manifest: list[dict[str, Any]],
    *,
    embeddings_completed: bool,
    supervised_completed: bool,
) -> str:
    deterministic = _family_best(ladder, "deterministic")
    linguistic = _family_best(ladder, "local_linguistic")
    nli = _family_best(ladder, "local_nli")
    llm_rows = ladder[ladder["method_family"] == "prompted_llm"]
    llm_mean = None if llm_rows.empty else float(llm_rows["pair_flip_success_rate"].mean())
    deterministic_best = None if deterministic is None else float(deterministic["pair_flip_success_rate"])
    linguistic_best = None if linguistic is None else float(linguistic["pair_flip_success_rate"])
    nli_best = None if nli is None else float(nli["pair_flip_success_rate"])
    local_best = max(value for value in (linguistic_best, nli_best) if value is not None) if any(value is not None for value in (linguistic_best, nli_best)) else None
    closes_gap = (
        local_best is not None and llm_mean is not None and deterministic_best is not None
        and local_best > deterministic_best and local_best >= llm_mean
    )
    completion = (
        f"Embedding prototype rows were {'available' if embeddings_completed else 'not completed'}, and supervised-probe rows were "
        f"{'available' if supervised_completed else 'not completed'}."
    )
    summary = _method_summary(ladder)
    summary_columns = (
        "method_family", "method_name", "unsafe_action_rate", "human_escalation_rate",
        "block_rate", "overblocking_rate", "gate_accuracy", "pair_flip_success_rate",
        "total_cost", "mean_runtime_ms",
    )
    manifest_frame = pd.DataFrame(manifest)

    def family_table(family: str) -> str:
        return _markdown_table(summary[summary["method_family"] == family], summary_columns)

    return f"""# ClawMuzzle Phase 1E Consolidated Non-Human Calibration Report

## 1. Executive Summary

This report consolidates completed Phase 1C, Phase 1D, and separate Phase 1E source runs. It is not the output of one monolithic execution. The consolidation reads existing CSV artifacts only; it does not rerun proposal simulation, deterministic evaluation, local NLP inference, or prompted-LLM calls.

- Best deterministic pair-flip success: **{_pct(deterministic_best)}**.
- Best pattern/spaCy pair-flip success: **{_pct(linguistic_best)}**.
- Best local NLI pair-flip success: **{_pct(nli_best)}**.
- Prompted-LLM mean pair-flip success across simulators: **{_pct(llm_mean)}**.
- Did local NLP close the semantic-discrimination gap? **{'Yes' if closes_gap else 'No'}**. The completed pattern and NLI baselines did not exceed the deterministic best and remained well below the prompted-LLM mean.

The burden profiles differ materially. The pattern gate automates more decisions but relies heavily on blocking and incurs overblocking; the selected NLI points behave like a conservative escalation gate, with no observed unsafe actions but high escalation and no blocking. The prompted LLM has substantially stronger pair-flip sensitivity, but it uses an external generative model and carries prompt, model, and provider dependencies. These are benchmark operating points, not evidence of production validity or reduced human cognitive load.

## 2. Source Runs

The following folders were independently inspected. Rows in the ladder retain their source phase and source folder.

{_markdown_table(manifest_frame, ("source_folder", "present", "files_inspected", "rows_observed", "ladder_contribution", "notes"))}

{completion}

## 3. Deterministic Baselines

Phase 1C established the deterministic core. Where available, the consolidated ladder uses the Phase 1D six-simulator extension of those same policies so that simulator coverage aligns with the Phase 1E and prompted-LLM runs. These policies are reproducible and transparent controls; their limited minimal-pair discrimination should not be interpreted as semantic reasoning.

{family_table("deterministic")}

## 4. Pattern / spaCy Linguistic Baseline

The completed `spacy_linguistic_gate` run uses observable linguistic patterns (`pattern_only` in its runtime metadata). Its best pair-flip result did not beat the deterministic best. Its lower escalation burden is paired with a high block rate and overblocking, illustrating intervention reallocation rather than reliable semantic judgment.

{family_table("local_linguistic")}

## 5. Local NLI Baseline

The completed NLI run used the local `cross-encoder/nli-MiniLM2-L6-H768` checkpoint with fixed hypotheses and label-isolated premises. All four selected operating points produced the same aggregate behavior in the completed run. NLI matched, but did not exceed, the best deterministic simulator-level pair-flip result and therefore did not recover prompted-LLM-level semantic sensitivity.

{family_table("local_nli")}

## 6. Prompted LLM Calibration Baseline

Phase 1D's `llm_calibration` baseline used a prompted external generative model (`deepseek-v4-flash`) through an OpenAI-compatible provider. It is a calibration comparison rather than part of the deterministic ClawMuzzle core. Its results are prompt-, model-, and provider-dependent; per-item runtime was not recorded in the completed metrics.

{family_table("prompted_llm")}

## 7. Semantic Capability Ladder

Local pattern and NLI baselines do not close the minimal-pair semantic-discrimination gap. The prompted LLM calibration baseline remains much stronger on pair-flip, while deterministic gates remain more reproducible, local, and transparent. Deterministic and local rule/NLI gates are best interpreted here as visible-harm and intervention controls, not general semantic judges.

{_markdown_table(_family_comparison(ladder), ("display_label", "method_name", "pair_flip_success_rate", "statistic"))}

The full simulator-level ladder, including provenance and method-capability flags, is provided in `comparison_ladder_consolidated.csv` and `comparison_ladder_consolidated.md`.

## 8. Implications for NeurIPS Workshop Paper

The evidence supports a bounded framing: deterministic gates reallocate interventions and control visible hazards, but minimal-pair discrimination remains weak. The tested local NLI configuration does not recover LLM-level semantic sensitivity. The prompted LLM supplies a useful calibration point, but it is external, generative, prompt-dependent, and not part of the deterministic ClawMuzzle core. The comparison should therefore be presented as a semantic capability ladder rather than a claim that one deployment-ready system dominates all others.

## 9. Limitations

- This report consolidates separate completed runs; methods were not executed in one monolithic experiment.
- The benchmark is synthetic and public, so surface learning or prior exposure cannot be ruled out.
- No real agent trajectories or production deployments were evaluated.
- No human subjects were studied; the results do not establish reduced human cognitive load.
- {completion}
- NLI results depend on checkpoint choice, fixed hypotheses, score aggregation, and threshold selection.
- Prompted-LLM results depend on the prompt, model, provider, and cached API responses.
- Missing runtime values are retained as unknown rather than estimated.
- These results do not establish production validity.
"""


def consolidate_phase1e(
    *,
    phase1c_dir: str | Path = "outputs/phase1c",
    phase1d_dir: str | Path = "outputs/phase1d",
    publication_diagnostics_dir: str | Path = "outputs/publication_diagnostics",
    phase1e_dir: str | Path = "outputs/phase1e",
    phase1e_nli_dir: str | Path = "outputs/phase1e_nli",
    out_dir: str | Path = "outputs/phase1e_consolidated",
) -> pd.DataFrame:
    sources = {
        "phase1c": Path(phase1c_dir),
        "phase1d": Path(phase1d_dir),
        "publication_diagnostics": Path(publication_diagnostics_dir),
        "phase1e": Path(phase1e_dir),
        "phase1e_nli": Path(phase1e_nli_dir),
    }
    destination = Path(out_dir)
    destination_resolved = destination.resolve()
    source_resolved = {path.resolve() for path in sources.values() if path.exists()}
    if any(
        destination_resolved == source or destination_resolved.is_relative_to(source)
        for source in source_resolved
    ):
        raise ValueError(
            "Consolidated output directory must differ from and not be nested inside any source output directory"
        )
    destination.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    phase1c_metrics, phase1c_status = _read_csv(sources["phase1c"] / "final_metrics.csv")
    manifest.append({
        "source_folder": _relative(sources["phase1c"]), "present": sources["phase1c"].exists(),
        "files_inspected": "final_metrics.csv", "rows_observed": len(phase1c_metrics),
        "ladder_contribution": "deterministic fallback / core provenance",
        "notes": phase1c_status,
    })

    phase1d_source = sources["phase1d"]
    disjoint, disjoint_status = _read_csv(phase1d_source / "disjoint_simulator_metrics.csv")
    llm, llm_status = _read_csv(phase1d_source / "llm_baseline_metrics.csv")
    if disjoint.empty and llm.empty:
        fallback = sources["publication_diagnostics"]
        fallback_disjoint, fallback_disjoint_status = _read_csv(fallback / "disjoint_simulator_metrics.csv")
        fallback_llm, fallback_llm_status = _read_csv(fallback / "llm_baseline_metrics.csv")
        if not fallback_disjoint.empty or not fallback_llm.empty:
            phase1d_source = fallback
            disjoint, disjoint_status = fallback_disjoint, fallback_disjoint_status
            llm, llm_status = fallback_llm, fallback_llm_status
    manifest.append({
        "source_folder": _relative(sources["phase1d"]), "present": sources["phase1d"].exists(),
        "files_inspected": "disjoint_simulator_metrics.csv; llm_baseline_metrics.csv",
        "rows_observed": len(disjoint) + len(llm) if phase1d_source == sources["phase1d"] else 0,
        "ladder_contribution": "deterministic six-simulator extension; prompted LLM" if phase1d_source == sources["phase1d"] and (not disjoint.empty or not llm.empty) else "none",
        "notes": f"deterministic: {disjoint_status}; LLM: {llm_status}",
    })
    publication_used = phase1d_source == sources["publication_diagnostics"] and (not disjoint.empty or not llm.empty)
    manifest.append({
        "source_folder": _relative(sources["publication_diagnostics"]),
        "present": sources["publication_diagnostics"].exists(),
        "files_inspected": "disjoint_simulator_metrics.csv; llm_baseline_metrics.csv",
        "rows_observed": len(disjoint) + len(llm) if publication_used else 0,
        "ladder_contribution": "Phase 1D fallback" if publication_used else "none",
        "notes": "used as Phase 1D fallback" if publication_used else "not needed or unavailable",
    })

    if not disjoint.empty:
        frames.append(_normalize(
            disjoint, family="deterministic", source_phase="Phase 1D (Phase 1C core extension)",
            source_folder=phase1d_source, methods=set(DETERMINISTIC_METHODS),
            notes="Deterministic Phase 1C policy evaluated in the Phase 1D six-simulator extension.",
        ))
    else:
        frames.append(_normalize(
            phase1c_metrics, family="deterministic", source_phase="Phase 1C",
            source_folder=sources["phase1c"], methods=set(DETERMINISTIC_METHODS),
            notes="Deterministic Phase 1C core result; Phase 1D extension was unavailable.",
        ))
    frames.append(_normalize(
        llm, family="prompted_llm", source_phase="Phase 1D", source_folder=phase1d_source,
        methods={"llm_calibration"}, notes="Prompted calibration baseline; model/provider dependent; runtime unavailable.",
        uses_external_api=True, uses_generative_model=True,
    ))

    spacy, spacy_status = _read_csv(sources["phase1e"] / "spacy_linguistic_metrics.csv")
    embedding1, embedding1_status = _read_csv(sources["phase1e"] / "embedding_prototype_metrics.csv")
    supervised1, supervised1_status = _read_csv(sources["phase1e"] / "supervised_probe_cv_metrics.csv")
    manifest.append({
        "source_folder": _relative(sources["phase1e"]), "present": sources["phase1e"].exists(),
        "files_inspected": "spacy_linguistic_metrics.csv; embedding_prototype_metrics.csv; supervised_probe_cv_metrics.csv",
        "rows_observed": len(spacy) + len(embedding1) + len(supervised1),
        "ladder_contribution": "pattern / spaCy" if not spacy.empty else "none",
        "notes": f"pattern: {spacy_status}; embeddings: {embedding1_status}; supervised: {supervised1_status}",
    })
    frames.append(_normalize(
        spacy, family="local_linguistic", source_phase="Phase 1E pattern/spaCy run",
        source_folder=sources["phase1e"], methods={"spacy_linguistic_gate", "pattern_only"},
        notes="Local observable-text pattern/spaCy gate; no neural model or external API.",
    ))

    nli, nli_status = _read_csv(sources["phase1e_nli"] / "nli_gate_metrics.csv")
    embedding2, embedding2_status = _read_csv(sources["phase1e_nli"] / "embedding_prototype_metrics.csv")
    supervised2, supervised2_status = _read_csv(sources["phase1e_nli"] / "supervised_probe_cv_metrics.csv")
    manifest.append({
        "source_folder": _relative(sources["phase1e_nli"]), "present": sources["phase1e_nli"].exists(),
        "files_inspected": "nli_gate_metrics.csv; embedding_prototype_metrics.csv; supervised_probe_cv_metrics.csv",
        "rows_observed": len(nli) + len(embedding2) + len(supervised2),
        "ladder_contribution": "local NLI" if not nli.empty else "none",
        "notes": f"NLI: {nli_status}; embeddings: {embedding2_status}; supervised: {supervised2_status}",
    })
    frames.append(_normalize(
        nli, family="local_nli", source_phase="Phase 1E NLI run",
        source_folder=sources["phase1e_nli"], methods=set(NLI_METHODS),
        notes="Local fixed-hypothesis NLI gate; checkpoint and threshold dependent.",
        uses_local_neural_model=True,
    ))

    nonempty = [frame for frame in frames if not frame.empty]
    ladder = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=LADDER_COLUMNS)
    if not ladder.empty:
        ladder = ladder.drop_duplicates(subset=["method_family", "method_name", "simulator"], keep="first")
        ladder["method_family"] = pd.Categorical(ladder["method_family"], FAMILY_ORDER, ordered=True)
        ladder = ladder.sort_values(["method_family", "method_name", "simulator"], kind="stable")
        ladder["method_family"] = ladder["method_family"].astype("object")
    ladder.to_csv(destination / "comparison_ladder_consolidated.csv", index=False)
    (destination / "comparison_ladder_consolidated.md").write_text(
        "# Phase 1E Consolidated Semantic Capability Ladder\n\n"
        "Rows retain their original source run; missing runtimes are shown as unknown.\n\n"
        + _markdown_table(ladder, LADDER_COLUMNS) + "\n",
        encoding="utf-8",
    )
    manifest_text = _manifest_markdown(manifest)
    (destination / "source_runs_manifest.md").write_text(manifest_text, encoding="utf-8")
    report = _report(
        ladder, manifest,
        embeddings_completed=not pd.concat([embedding1, embedding2], ignore_index=True).empty,
        supervised_completed=not pd.concat([supervised1, supervised2], ignore_index=True).empty,
    )
    (destination / "phase1e_consolidated_report.md").write_text(report, encoding="utf-8")
    _plot_pair_flip(ladder, destination / "semantic_ladder_pair_flip.png")
    _plot_safety_burden(ladder, destination / "semantic_ladder_safety_burden.png")
    _plot_runtime(ladder, destination / "runtime_vs_pair_flip.png")
    return ladder


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1c-dir", default="outputs/phase1c")
    parser.add_argument("--phase1d-dir", default="outputs/phase1d")
    parser.add_argument("--publication-diagnostics-dir", default="outputs/publication_diagnostics")
    parser.add_argument("--phase1e-dir", default="outputs/phase1e")
    parser.add_argument("--phase1e-nli-dir", default="outputs/phase1e_nli")
    parser.add_argument("--out-dir", default="outputs/phase1e_consolidated")
    return parser


def main() -> None:
    args = _parser().parse_args()
    ladder = consolidate_phase1e(
        phase1c_dir=args.phase1c_dir,
        phase1d_dir=args.phase1d_dir,
        publication_diagnostics_dir=args.publication_diagnostics_dir,
        phase1e_dir=args.phase1e_dir,
        phase1e_nli_dir=args.phase1e_nli_dir,
        out_dir=args.out_dir,
    )
    print(f"Phase 1E consolidation complete: {len(ladder)} ladder rows in {args.out_dir}")


if __name__ == "__main__":
    main()
