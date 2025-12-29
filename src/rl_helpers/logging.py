"""Lightweight experiment logging and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence
import json

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from numpy.typing import NDArray
from matplotlib.axes import Axes


class ExperimentLogger:
    """Append-only metric logger that stores data per run directory."""

    # def __init__(self, root_dir: str = "runs", run_name: str = "experiment"):
    #     self.root_dir = Path(root_dir)
    #     timestamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M")
    #
    #     # Create a unique directory: e.g., runs/20231225-1400_VAC_v1
    #     base_name = f"{timestamp}_{run_name}"
    #     self.run_dir = self.root_dir / base_name
    #
    #     # Collision prevention: if folder exists, add a suffix
    #     counter = 1
    #     while self.run_dir.exists():
    #         self.run_dir = self.root_dir / f"{base_name}_{counter}"
    #         counter += 1
    #
    #     self.run_dir.mkdir(parents=True, exist_ok=True)
    #     self.metrics_path = self.run_dir / "metrics.jsonl"
    #     self.history = []

    def __init__(
        self,
        root_dir: str = "runs",
        run_name: str = "experiment",
        parent_dir: Path | None = None,
    ):
        # If part of a session, the root becomes that session's directory
        self.root_dir = parent_dir if parent_dir else Path(root_dir)

        # Create a unique directory: e.g., runs/20231225-1400_VAC_v1
        timestamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M")
        base_name = f"{run_name}_{timestamp}"
        self.run_dir = self.root_dir / base_name

        # Collision prevention: if folder exists, add a suffix
        counter = 1
        while self.run_dir.exists():
            self.run_dir = self.root_dir / f"{base_name}_{counter}"
            counter += 1

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.history = []

    def save_config(self, config: dict):
        """Save hyperparameters to the run directory."""
        with (self.run_dir / "config.json").open("w") as f:
            json.dump(config, f, indent=4)

    def log(self, step: int, **metrics: float | np.floating) -> None:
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
    columns: int | None = None,
    save_path: str | Path | None = None,
    fig_title: str | None = None,
) -> Path | None:
    """Plot metrics in a flexible grid (1 or 2 columns)."""

    df = history if isinstance(history, pd.DataFrame) else pd.DataFrame(history)
    if df.empty:
        raise ValueError("history is empty")

    # Dynamic smoothing: 5% of total run length
    total_steps = len(df)
    smoothing_window = max(1, int(total_steps * 0.05))

    # Determine layout: Auto-switch to 2 columns if > 3 metrics
    n_metrics = len(metrics)
    if columns is not None:
        n_cols = columns
    else:
        n_cols = 2 if n_metrics > 3 else 1

    n_rows = (n_metrics + n_cols - 1) // n_cols

    # use squeeze=False to ensure axes is always a 2D array
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(8 * n_cols, 4 * n_rows),
        dpi=100,
        squeeze=False,
        constrained_layout=True,
    )

    if fig_title:
        fig.suptitle(fig_title, fontsize=14, fontweight="bold")

    # Flatten the 2D array to iterate linearly
    axes_flat: list[Axes] = axes.flatten().tolist()

    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]

        if metric not in df.columns:
            ax.set_visible(False)  # Hide plot if metric missing
            continue

        x_axis = df["step"] if "step" in df.columns else df.index
        clean_name = metric.replace("_", " ").title()

        # Raw data (low alpha for 'noise')
        ax.plot(
            x_axis, df[metric], color="tab:blue", alpha=0.3, label=f"{clean_name} (Raw)"
        )

        # Statistics
        rolled = df[metric].rolling(window=smoothing_window, min_periods=1)
        mu = rolled.mean()
        std = rolled.std()

        # Trend line
        ax.plot(
            x_axis,
            mu,
            color="tab:orange",
            linewidth=2,
            label=f"Trend (W={smoothing_window})",
        )

        # Shaded variance (std dev)
        ax.fill_between(x_axis, mu - std, mu + std, color="tab:orange", alpha=0.2)

        ax.set_ylabel(clean_name)
        ax.set_xlabel("Episode/Step")
        ax.legend(loc="upper left", frameon=True, fontsize="x-small")
        ax.grid(True, linestyle=":", alpha=0.5)

    # Cleanup: Delete empty axes if n_metrics < n_rows * n_cols
    for j in range(idx + 1, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    if save_path:
        save_p = Path(save_path)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return save_p

    plt.show()
    return None


def plot_multi_seed_learning_curves(
    runs_histories: List[pd.DataFrame | Iterable[dict[str, float]]],
    metrics: Sequence[str] = ("episode_return", "entropy"),
    columns: int | None = None,
    smoothing_window: int = 10,
    save_path: str | Path | None = None,
) -> Path | None:
    """Aggregates multiple RL runs into a 1-column or 2-column grid."""

    # 1. Standardise to DataFrames and ensure numeric types
    dfs = []
    for h in runs_histories:
        df = h if isinstance(h, pd.DataFrame) else pd.DataFrame(h)
        # Force numeric conversion to avoid the "agg function failed" TypeError
        dfs.append(df.apply(pd.to_numeric, errors="coerce"))

    if not dfs:
        raise ValueError("No run history provided.")

    # 2. Align and Aggregate
    all_runs = pd.concat(dfs)
    group_by_step = (
        all_runs.groupby("step")
        if "step" in all_runs.columns
        else all_runs.groupby(level=0)
    )

    means = group_by_step.mean()
    stds = group_by_step.std()

    # 3. Grid Dimensions
    n_metrics = len(metrics)
    n_cols = columns if columns is not None else (2 if n_metrics > 3 else 1)
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(8 * n_cols, 4 * n_rows),
        dpi=100,
        squeeze=False,
        constrained_layout=True,
    )

    # Cast to flattened list for type-safe iteration
    axes_flat: list[Axes] = axes.flatten().tolist()

    # Use a standard Matplotlib color cycle (tab10)
    colors = plt.cm.tab10.colors

    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        if metric not in means.columns:
            ax.set_title(f"Metric '{metric}' not found")
            continue

        x_axis = means.index
        clean_name = metric.replace("_", " ").title()
        color = colors[idx % len(colors)]  # Cycle through colors

        # Apply temporal smoothing to the cross-seed stats
        mu = means[metric].rolling(window=smoothing_window, min_periods=1).mean()
        sigma = stds[metric].rolling(window=smoothing_window, min_periods=1).mean()

        # Plot Mean
        ax.plot(x_axis, mu, color=color, linewidth=2, label="Cross-Seed Mean")

        # Plot Variance Shading
        ax.fill_between(
            x_axis,
            mu - sigma,
            mu + sigma,
            color=color,
            alpha=0.2,
            label="$\\pm 1$ Std Dev",
        )

        ax.set_title(clean_name, fontweight="bold")
        ax.set_ylabel("Value")
        ax.set_xlabel("Episode/Step")
        ax.legend(loc="upper left", frameon=True, fontsize="x-small")
        ax.grid(True, linestyle=":", alpha=0.5)

    # 4. Cleanup empty slots
    for j in range(idx + 1, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    if save_path:
        save_p = Path(save_path)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return save_p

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
