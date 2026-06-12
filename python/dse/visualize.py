"""Pareto-front visualization utilities."""

from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_pareto_front(
    df: pd.DataFrame,
    objective_cols: List[str],
    directions: List[str],
    pareto_df: Optional[pd.DataFrame] = None,
    figsize: tuple = (10, 4),
    title: str = "DSE Pareto Front",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot 2-D projections of the Pareto front.

    Parameters
    ----------
    df : pd.DataFrame
        All evaluated configs.
    objective_cols : list of str
        Metrics to plot (max 3 recommended).
    directions : list of str
        "minimize" or "maximize" per objective.
    pareto_df : pd.DataFrame, optional
        If provided, highlights Pareto-optimal points.
    figsize : tuple
        Matplotlib figure size.
    title : str
        Plot title.
    save_path : str, optional
        If given, saves figure to disk.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_obj = len(objective_cols)
    n_plots = n_obj * (n_obj - 1) // 2
    if n_plots == 0:
        raise ValueError("Need at least 2 objectives to plot.")

    cols = int(np.ceil(np.sqrt(n_plots)))
    rows = int(np.ceil(n_plots / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if n_plots == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    plot_idx = 0
    for i in range(n_obj):
        for j in range(i + 1, n_obj):
            ax = axes[plot_idx]
            x_col = objective_cols[j]
            y_col = objective_cols[i]

            ax.scatter(df[x_col], df[y_col], c="lightgray", s=10, alpha=0.5, label="All configs")
            if pareto_df is not None:
                ax.scatter(pareto_df[x_col], pareto_df[y_col], c="red", s=40, marker="x", label="Pareto front")

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.3)
            ax.legend()
            plot_idx += 1

    # Hide unused subplots
    for idx in range(plot_idx, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_objective_distribution(
    df: pd.DataFrame,
    objective_cols: List[str],
    figsize: tuple = (10, 3),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Histograms of objective distributions."""
    n_obj = len(objective_cols)
    fig, axes = plt.subplots(1, n_obj, figsize=figsize)
    if n_obj == 1:
        axes = [axes]

    for ax, col in zip(axes, objective_cols):
        ax.hist(df[col], bins=50, color="steelblue", edgecolor="white")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_yscale("log")
        ax.grid(True, ls="--", alpha=0.3)

    fig.suptitle("Objective Distributions", fontsize=12)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig
