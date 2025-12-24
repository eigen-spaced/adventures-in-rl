"""Lightweight experiment logging and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Union
import json

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from numpy.typing import NDArray


class ExperimentLogger:
    """Append-only metric logger that stores data per run directory."""

    def __init__(
        self, root_dir: str | Path = "runs", run_name: str | None = None
    ) -> None:
        self.root_dir = Path(root_dir)
        self.run_dir = self.root_dir / (
            run_name or pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S")
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.history: list[dict[str, float]] = []

    def log(self, step: int, **metrics: float) -> None:
        """Record metrics for the given timestep or iteration."""

        entry = {"step": step, **metrics}
        self.history.append(entry)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def as_dataframe(self) -> pd.DataFrame:
        """Return the recorded metrics as a DataFrame."""

        if self.history:
            return pd.DataFrame(self.history)
        if not self.metrics_path.exists():
            return pd.DataFrame()
        return pd.read_json(self.metrics_path, lines=True)

    def latest(self) -> dict[str, float]:
        """Return the most recent log entry."""

        if not self.history and self.metrics_path.exists():
            df = pd.read_json(self.metrics_path, lines=True)
            if df.empty:
                return {}
            return df.iloc[-1].to_dict()
        return self.history[-1] if self.history else {}


def plot_learning_curves(
    history: pd.DataFrame | Iterable[dict[str, float]],
    metrics: Sequence[str] = ("episode_return", "loss"),
    smoothing_window: int = 10,
    save_path: str | Path | None = None,
) -> Path | None:
    """Plot moving averages for the selected metrics."""

    if isinstance(history, pd.DataFrame):
        df = history.copy()
    else:
        df = pd.DataFrame(history)

    if df.empty:
        raise ValueError("history is empty; log metrics before plotting")

    fig, axes = plt.subplots(
        len(metrics), 1, figsize=(12, 5 * len(metrics)), sharex=True, dpi=100
    )
    if len(metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(metrics):
        if metric not in df.columns:
            continue
        axes[idx].plot(df["step"], df[metric], label=metric, alpha=0.5)
        rolled = df[metric].rolling(window=smoothing_window, min_periods=1).mean()
        axes[idx].plot(df["step"], rolled, label=f"{metric} (smooth)")
        axes[idx].set_ylabel(metric)
        axes[idx].legend(loc="best")
        axes[idx].grid(True, linestyle="--", alpha=0.3)

    axes[-1].set_xlabel("Step")
    fig.tight_layout()

    if save_path is not None:
        output_path = Path(save_path)
        # Set dpi=300 and bbox_inches='tight' for crisp, unclipped saves
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return output_path

    plt.show()
    return None


def plot_advantage_distribution(
    advantages: list[float] | NDArray[np.float64], save_path: str | Path
) -> None:
    """
    Visualises the distribution of policy gradient advantages.
    """
    adv_array = np.asarray(advantages, dtype=np.float64)

    # layout='constrained' is the modern replacement for tight_layout()
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")

    ax.hist(
        adv_array,
        bins=50,
        color="steelblue",
        edgecolor="black",
        alpha=0.7,
        label=r"Advantage ($\hat{A}$)",
    )

    # Red dashed line to quickly spot distribution shift/bias
    ax.axvline(0, color="crimson", linestyle="--", linewidth=2, label="Zero Baseline")

    ax.set(
        title="Distribution of Standardised Advantages",
        xlabel="Advantage Value",
        ylabel="Frequency",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(save_path)
    plt.close(fig)

    plt.show()
    return None
