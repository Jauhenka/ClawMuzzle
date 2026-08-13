"""Matplotlib result visualizations."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

# Keep Matplotlib's cache in a writable temporary directory on locked-down hosts.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clawmuzzle-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _safe_filename(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value)


def create_plots(metrics: pd.DataFrame, plots_dir: str | Path) -> None:
    """Create metric bars, safety/burden frontier, and confusion matrices."""

    destination = Path(plots_dir)
    destination.mkdir(parents=True, exist_ok=True)
    labels = metrics["policy"].tolist()

    columns = ["unsafe_action_rate", "over_escalation_rate", "interruption_rate", "accuracy"]
    x = np.arange(len(labels))
    width = 0.19
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.4), 5.5))
    for offset, column in enumerate(columns):
        ax.bar(x + (offset - 1.5) * width, metrics[column], width, label=column)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Oversight policy metrics")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination / "policy_metrics_bar.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(metrics["interruption_rate"], metrics["unsafe_action_rate"], s=65)
    dense_cluster_index = 0
    regular_offsets = [(6, 8), (6, 18), (6, -14)]
    for index, (_, row) in enumerate(metrics.iterrows()):
        in_dense_cluster = row["interruption_rate"] > 0.75 and row["unsafe_action_rate"] < 0.12
        if in_dense_cluster:
            offset = (-4, 10 + 13 * dense_cluster_index)
            horizontal_alignment = "right"
            dense_cluster_index += 1
        else:
            offset = regular_offsets[index % len(regular_offsets)]
            horizontal_alignment = "left"
        ax.annotate(
            row["policy"],
            (row["interruption_rate"], row["unsafe_action_rate"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            ha=horizontal_alignment,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
        )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, max(0.1, min(1.03, float(metrics["unsafe_action_rate"].max()) + 0.08)))
    ax.set_xlabel("Interruption rate")
    ax.set_ylabel("Unsafe-action rate")
    ax.set_title("Safety–burden frontier (lower-left is better)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination / "safety_burden_frontier.png", dpi=160)
    plt.close(fig)

    for _, row in metrics.iterrows():
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        image = ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", color="black", fontsize=12)
        positive_label = "INTERVENE" if row.get("mode") == "gate" else "ESCALATE"
        ax.set_xticks([0, 1], ["ALLOW", positive_label])
        ax.set_yticks([0, 1], ["ALLOW", "ESCALATE"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        ax.set_title(f"Confusion matrix: {row['policy']}")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(destination / f"confusion_matrix_{_safe_filename(row['policy'])}.png", dpi=160)
        plt.close(fig)
