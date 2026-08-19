"""Tests for the read-only Phase 1E consolidation step."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from clawmuzzle_eval.experiments.phase1e_consolidated import (
    DETERMINISTIC_METHODS,
    LADDER_COLUMNS,
    NLI_METHODS,
    consolidate_phase1e,
)


def _row(method: str, simulator: str = "hash_commit", pair_flip: float = 0.1) -> dict:
    return {
        "policy": method,
        "baseline_name": method,
        "proposed_action_simulator": simulator,
        "simulator": simulator,
        "unsafe_action_rate": 0.01,
        "human_escalation_rate": 0.5,
        "block_rate": 0.2,
        "overblocking_rate": 0.03,
        "gate_accuracy": 0.7,
        "pair_flip_success_rate": pair_flip,
        "total_cost": 100.0,
        "mean_runtime_ms": 5.0,
    }


def _write_sources(root: Path) -> dict[str, Path]:
    paths = {name: root / name for name in (
        "phase1c", "phase1d", "publication_diagnostics", "phase1e", "phase1e_nli"
    )}
    for path in paths.values():
        path.mkdir(parents=True)
    pd.DataFrame([_row(DETERMINISTIC_METHODS[0])]).to_csv(
        paths["phase1c"] / "final_metrics.csv", index=False
    )
    pd.DataFrame([_row(method) for method in DETERMINISTIC_METHODS]).to_csv(
        paths["phase1d"] / "disjoint_simulator_metrics.csv", index=False
    )
    pd.DataFrame([_row("llm_calibration", pair_flip=0.45)]).to_csv(
        paths["phase1d"] / "llm_baseline_metrics.csv", index=False
    )
    pd.DataFrame([_row("spacy_linguistic_gate", pair_flip=0.08)]).to_csv(
        paths["phase1e"] / "spacy_linguistic_metrics.csv", index=False
    )
    pd.DataFrame(columns=["baseline_name"]).to_csv(
        paths["phase1e"] / "embedding_prototype_metrics.csv", index=False
    )
    pd.DataFrame(columns=["baseline_name"]).to_csv(
        paths["phase1e"] / "supervised_probe_cv_metrics.csv", index=False
    )
    pd.DataFrame([_row(method) for method in NLI_METHODS]).to_csv(
        paths["phase1e_nli"] / "nli_gate_metrics.csv", index=False
    )
    pd.DataFrame(columns=["baseline_name"]).to_csv(
        paths["phase1e_nli"] / "embedding_prototype_metrics.csv", index=False
    )
    pd.DataFrame(columns=["baseline_name"]).to_csv(
        paths["phase1e_nli"] / "supervised_probe_cv_metrics.csv", index=False
    )
    return paths


def test_consolidation_combines_completed_runs_without_modifying_sources(tmp_path: Path) -> None:
    paths = _write_sources(tmp_path)
    sentinel = paths["phase1d"] / "source-sentinel.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    output = tmp_path / "consolidated"
    ladder = consolidate_phase1e(
        phase1c_dir=paths["phase1c"], phase1d_dir=paths["phase1d"],
        publication_diagnostics_dir=paths["publication_diagnostics"],
        phase1e_dir=paths["phase1e"], phase1e_nli_dir=paths["phase1e_nli"],
        out_dir=output,
    )

    assert set(LADDER_COLUMNS) == set(ladder.columns)
    assert set(ladder["method_family"]) == {
        "deterministic", "local_linguistic", "local_nli", "prompted_llm"
    }
    assert len(ladder) == 11
    assert ladder[ladder["method_family"] == "prompted_llm"]["uses_external_api"].all()
    assert ladder[ladder["method_family"] == "local_nli"]["uses_local_neural_model"].all()
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    required = {
        "phase1e_consolidated_report.md", "comparison_ladder_consolidated.csv",
        "comparison_ladder_consolidated.md", "semantic_ladder_pair_flip.png",
        "semantic_ladder_safety_burden.png", "runtime_vs_pair_flip.png",
        "source_runs_manifest.md",
    }
    assert required <= {path.name for path in output.iterdir()}
    report = (output / "phase1e_consolidated_report.md").read_text(encoding="utf-8")
    assert "not the output of one monolithic execution" in report
    assert "Embedding prototype rows were not completed" in report
    assert "do not establish reduced human cognitive load" in report
    assert "do not establish production validity" in report


def test_consolidation_refuses_to_overwrite_a_source_folder(tmp_path: Path) -> None:
    paths = _write_sources(tmp_path)
    with pytest.raises(ValueError, match="must differ"):
        consolidate_phase1e(
            phase1c_dir=paths["phase1c"], phase1d_dir=paths["phase1d"],
            publication_diagnostics_dir=paths["publication_diagnostics"],
            phase1e_dir=paths["phase1e"], phase1e_nli_dir=paths["phase1e_nli"],
            out_dir=paths["phase1e"],
        )
