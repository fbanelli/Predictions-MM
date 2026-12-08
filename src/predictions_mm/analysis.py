"""Analysis and visualization helpers for simulation and best-response results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .simulation import Simulation

MATCHING_LABELS: dict[str, str] = {
    "SD-random": "RSD",
    "Boston-random": "Boston",
    "DA-random": "DA",
    "SD-by_result": "SD",
}

STRATEGY_LABELS: dict[str, str] = {
    "best_for_cheap": "Strategic",
    "best_for_student": "Truthful",
}


def read_sims(no: int, path: str | Path = "Simulation_results") -> list[Simulation]:
    """Load config metadata for ``no`` previously run simulations from ``path``."""
    base_dir = Path(path)
    all_sims: list[Simulation] = []
    for n in range(no):
        sim = Simulation(base_dir / f"config{n}.csv")
        sim.read(load_results=False)
        all_sims.append(sim)
    return all_sims


def _config_matches(sim: Simulation, fixed_pars: dict[str, Any]) -> bool:
    if sim.config is None:
        return False
    cfg_dict = sim.config.to_dict(csv_keys=True)
    return all(cfg_dict.get(k) == v for k, v in fixed_pars.items())


def collect_utility_dataframe(
    sims: list[Simulation],
    fixed_pars: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Collect last-school utility and metadata across matching simulations into a DataFrame."""
    fixed = fixed_pars or {}
    rows: list[dict[str, Any]] = []

    for sim in sims:
        if not _config_matches(sim, fixed):
            continue
        if sim.results is None:
            sim.read(load_results=True)
        assert sim.config is not None and sim.results is not None

        i_sch = sim.config.no_schools - 1
        comp_n = sim.config.no_schools * sim.config.school_capacity / sim.config.no_students
        rows.append(
            {
                "Matching algorithm": MATCHING_LABELS.get(
                    sim.config.matching_algorithm, sim.config.matching_algorithm
                ),
                "Average utility": sim.results["utility"].iloc[i_sch],
                "Interaction": STRATEGY_LABELS.get(
                    sim.results["strategy"].iloc[i_sch], sim.results["strategy"].iloc[i_sch]
                ),
                "utility_sign": sim.config.utility_sign,
                "mu": sim.config.mu,
                "sigma": sim.config.sigma,
                "competition": comp_n,
                "seed": sim.config.random_seed_no,
            }
        )

    return pd.DataFrame(rows)


def read_best_response_data(
    file_name: str | Path = "best_response.csv",
    attribute_bins: list[list[int]] | None = None,
) -> list[tuple[float, float, int, float, float, list[float]]]:
    """Extract the sequence of best-response states from a ``find_equilibria`` CSV."""
    bins = attribute_bins if attribute_bins is not None else [[0], [1, 2, 3, 4, 5]]
    df = pd.read_csv(file_name)

    def welfare_by_bin(df_cur: pd.DataFrame) -> list[float]:
        return [
            float(np.mean([np.mean(df_cur[f"welfare-{a}"]) for a in a_list]))
            for a_list in bins
        ]

    results: list[tuple[float, float, int, float, float, list[float]]] = []
    no_rounds = int(df["round"].max())

    for r in range(no_rounds + 1):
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
    sims: list[Simulation],
    fixed_pars: dict[str, Any] | None = None,
    *,
    show: bool = True,
) -> plt.Figure:
    """Compare Truthful vs. Strategic utility across matching algorithms for pos/neg utility."""
    df = collect_utility_dataframe(sims, fixed_pars=fixed_pars)
    sns.set_theme(font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    palette = sns.color_palette(["#437CDF", "#70AD47"])

    for ax, sign, title in zip(
        axes,
        ("pos", "neg"),
        ("Positive utility", "Negative utility"),
        strict=True,
    ):
        subset = df[df["utility_sign"] == sign].drop_duplicates()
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
    file_name: str | Path = "best_response.csv",
    *,
    show: bool = True,
) -> plt.Figure:
    """Plot the 2D utility trajectory along the best-response path."""
    results = read_best_response_data(file_name)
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
