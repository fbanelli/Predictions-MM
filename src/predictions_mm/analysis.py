"""Analysis and visualization helpers for simulation and best-response results."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import MatchingConfig, SimulationConfig
from .simulation import Simulation, SimulationResult

MATCHING_LABELS: dict[tuple[str, str], str] = {
    ("sd", "random"): "RSD",
    ("boston", "random"): "Boston",
    ("da", "random"): "DA",
    ("sd", "by_result"): "SD",
}

STRATEGY_LABELS: dict[str, str] = {
    "strategic": "Strategic",
    "truthful": "Truthful",
    "baseline": "Baseline",
}


def _matching_label(matching: MatchingConfig) -> str:
    return MATCHING_LABELS.get(
        (matching.mechanism, matching.priority),
        f"{matching.mechanism}-{matching.priority}",
    )


def _config_matches(config: SimulationConfig, fixed_pars: dict[str, Any]) -> bool:
    for key, expected in fixed_pars.items():
        obj: Any = config
        for attr in key.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj != expected:
            return False
    return True


def _to_result(item: SimulationResult | Simulation) -> SimulationResult:
    if isinstance(item, SimulationResult):
        return item
    if item.results is None:
        return item.simulate()
    return item.results


def collect_utility_dataframe(
    runs: Sequence[SimulationResult | Simulation],
    fixed_pars: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Collect last-school utility and metadata across matching runs into a tidy DataFrame."""
    fixed = fixed_pars or {}
    rows: list[dict[str, Any]] = []

    for item in runs:
        if not _config_matches(item.config, fixed):
            continue
        res = _to_result(item)
        cfg = res.config
        i_sch = cfg.num_schools - 1
        comp_n = cfg.num_schools * cfg.school_capacity / cfg.num_students
        strat = str(res.schools["strategy"].iloc[i_sch])
        rows.append(
            {
                "Matching algorithm": _matching_label(cfg.matching),
                "Average utility": float(res.schools["utility"].iloc[i_sch]),
                "Interaction": STRATEGY_LABELS.get(strat, strat),
                "negative_utility": cfg.interaction.negative_utility,
                "student_mu": cfg.student_mu,
                "student_sigma": cfg.student_sigma,
                "competition": comp_n,
                "seed": cfg.seed,
            }
        )

    return pd.DataFrame(rows)


def read_best_response_data(
    data: pd.DataFrame | str | Path,
    attribute_bins: list[list[int]] | None = None,
) -> list[tuple[float, float, int, float, float, list[float]]]:
    """Extract the sequence of best-response states from a ``find_equilibria`` DataFrame or CSV."""
    bins = attribute_bins if attribute_bins is not None else [[0], [1, 2, 3, 4, 5]]
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)

    def welfare_by_bin(df_cur: pd.DataFrame) -> list[float]:
        return [
            float(np.mean([np.mean(df_cur[f"welfare-{a}"]) for a in a_list]))
            for a_list in bins
        ]

    results: list[tuple[float, float, int, float, float, list[float]]] = []
    num_rounds = int(df["round"].max())

    for r in range(num_rounds + 1):
        if r == 0:
            df_orig = df[(df["round"] == 1) & (df["strategy"] == 0)]
            u0 = float(df_orig["utility_0"].mean())
            u1 = float(df_orig["utility_1"].mean())
            w = float(df_orig["welfare"].mean())
            strategy = float(df_orig["strategy"].min())
            results.append((u0, u1, 2, w, strategy, welfare_by_bin(df_orig)))
        else:
            df_now = df[(df["round"] == r) & (df["best_str"])]
            if df_now.empty:
                continue
            u0 = float(df_now["utility_0"].mean())
            u1 = float(df_now["utility_1"].mean())
            deciding = int(df_now["deciding_agent"].min())
            strategy = float(df_now["strategy"].min())
            w = float(df_now["welfare"].mean())
            if u0 != results[-1][0] or u1 != results[-1][1]:
                results.append((u0, u1, deciding, w, strategy, welfare_by_bin(df_now)))

    return results


def plot_utility_comparison(
    runs: Sequence[SimulationResult | Simulation],
    fixed_pars: dict[str, Any] | None = None,
    *,
    show: bool = True,
) -> plt.Figure:
    """Compare Truthful vs. Strategic utility across matching algorithms for pos/neg utility."""
    df = collect_utility_dataframe(runs, fixed_pars=fixed_pars)
    sns.set_theme(font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    palette = sns.color_palette(["#437CDF", "#70AD47"])

    for ax, is_neg, title in zip(
        axes,
        (False, True),
        ("Positive utility", "Negative utility"),
        strict=True,
    ):
        subset = df[df["negative_utility"] == is_neg].drop_duplicates()
        if not subset.empty:
            sns.barplot(
                x="Matching algorithm",
                y="Average utility",
                hue="Interaction",
                data=subset,
                palette=palette,
                hue_order=["Truthful", "Strategic"],
                ax=ax,
            )
        ax.set_title(title)

    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_best_response(
    data: pd.DataFrame | str | Path,
    *,
    show: bool = True,
) -> plt.Figure:
    """Plot the 2D utility trajectory along the best-response path."""
    results = read_best_response_data(data)
    fig, ax = plt.subplots(1, figsize=(5.0, 2.4))
    colors = ["#437CDF", "#70AD47", "black"]

    xs = [res[0] for res in results]
    ys = [res[1] for res in results]
    cs = [colors[min(res[2], 2)] for res in results]
    ax.scatter(xs, ys, color=cs)
    for i in range(len(results) - 1):
        ax.annotate(
            "",
            xy=(xs[i + 1], ys[i + 1]),
            xytext=(xs[i], ys[i]),
            arrowprops={"arrowstyle": "->", "color": colors[min(results[i + 1][2], 2)]},
        )
    ax.set_xlabel("School 0 utility")
    ax.set_ylabel("School 1 utility")
    fig.tight_layout()
    if show:
        plt.show()
    return fig
