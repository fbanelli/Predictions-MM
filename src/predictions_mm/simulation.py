"""Simulation runner, experiment sweeps, and best-response equilibrium search."""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .attributes import Attributes
from .config import SimulationConfig
from .model import Market

DEFAULT_SEEDS: tuple[int, ...] = (
    97, 9301, 1807, 2184, 4089, 2695, 3807, 1608, 2318, 3240,
    2700, 9358, 3794, 8381, 962, 9570, 8114, 9371, 9455, 7397,
)


class Simulation:
    """Runs a single market simulation from a ``SimulationConfig``."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config: SimulationConfig = config if config is not None else SimulationConfig()
        self.results: pd.DataFrame | None = None

    def simulate(
        self,
        given_strategies: list[tuple[str, float]] | None = None,
    ) -> pd.DataFrame:
        """Run the simulation and return the per-school results DataFrame.

        Parameters
        ----------
        given_strategies:
            Optional list of ``(strategy_name, misbehaviour_pct)`` pairs, one per school.
            When omitted, school strategies are parsed from ``config.market_structure``.
        """
        config = self.config
        rng = np.random.RandomState(config.random_seed_no)
        market = Market(config, rng=rng)
        market.generate()

        if not given_strategies:
            parts = config.market_structure.split("-")
            for school in market.schools:
                school.strategy = parts[1]
            if len(parts) > 2:
                market.schools[-1].strategy = parts[3]
        else:
            if len(given_strategies) != len(market.schools):
                raise ValueError(
                    f"Expected {len(market.schools)} strategies, got {len(given_strategies)}"
                )
            for school, (strat_name, misbehaviour_pct) in zip(
                market.schools, given_strategies, strict=True
            ):
                school.strategy = strat_name
                school.misbehaviour_amount = misbehaviour_pct * config.max_eval_score

        for year in range(config.no_years):
            market.iterate_once(year)

        res_keys = ["attributes", "strategy", "utility", "welfare", "average_student"]
        res_keys.extend(f"welfare{a.id()}" for a in config.all_attr_types)
        res_keys.extend(f"utility_strategy_{strat}" for strat in config.all_strategies)
        sim_results: dict[str, list[Any]] = {k: [] for k in res_keys}

        for school in market.schools:
            sim_results["attributes"].append(school.attr.eval)
            sim_results["strategy"].append(school.strategy)
            sim_results["utility"].append(school.utility)
            for strat in school.all_strategies:
                sim_results[f"utility_strategy_{strat}"].append(
                    school.stats[f"utility_strategy_{strat}"]
                )
            sim_results["welfare"].append(school.stats["welfare"])
            sim_results["average_student"].append(school.stats["average_student"])
            for attr_type in config.all_attr_types:
                sim_results[f"welfare{attr_type.id()}"].append(
                    school.stats[f"welfare{attr_type.id()}"]
                )

        self.results = pd.DataFrame(data=sim_results)
        return self.results

    def plot_eval_attribute_distribution(
        self,
        n: int,
        rng: np.random.RandomState | None = None,
    ) -> plt.Axes:
        """Sample ``n`` student attributes and plot a histogram of their evaluation scores."""
        gen = rng if rng is not None else np.random.RandomState(self.config.random_seed_no)
        scores = [
            Attributes.sample(
                self.config.no_eval_attributes,
                self.config.scale_eval_attributes,
                self.config.mu,
                self.config.sigma,
                gen,
                eval_criteria=self.config.eval_criteria,
            ).eval_score()
            for _ in range(n)
        ]
        _, ax = plt.subplots()
        ax.hist(scores)
        return ax


def run_experiments(configs: list[SimulationConfig]) -> list[Simulation]:
    """Run a batch of simulations in memory and return the completed ``Simulation`` objects."""
    sims: list[Simulation] = []
    for cfg in configs:
        sim = Simulation(cfg)
        sim.simulate()
        sims.append(sim)
    return sims


def paper_experiment_configs(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> list[SimulationConfig]:
    """Build the parameter sweep of ``SimulationConfig`` instances from the paper."""
    base = SimulationConfig(
        no_eval_attributes=1,
        scale_eval_attributes=5,
        eval_criteria="sum",
        cheap_bound=-1.0,
        no_known_schools=1,
        school_attribute_values="all_max",
        no_years=100,
        recommendation_strategy="KNN",
        student_obs_noise=0.05,
        no_years_rs=3,
        alpha=0.95,
        misbehaviour_pct=0.04,
        k=3,
    )

    grid = itertools.product(
        seeds,
        [(3.2, 3.0), (3.2, 0.65), (1.0, 3.0)],
        ["SD-random", "Boston-random", "DA-random", "SD-by_result"],
        ["pos_min", "neg_min"],
        [(10, 20, 200, 10), (10, 5, 200, 10), (10, 80, 200, 10)],
        [
            "all-best_for_student-one-best_for_cheap",
            "all-best_for_student-one-best_for_student",
        ],
        [0.0005, 0.5, 1.5],
        [1.0, 0.5],
    )

    return [
        replace(
            base,
            random_seed_no=seed,
            mu=mu,
            sigma=sigma,
            matching_algorithm=alg,
            utility_composition=util,
            no_schools=no_schools,
            school_capacity=cap,
            no_students=no_students,
            rec_size=rec_size,
            market_structure=structure,
            rs_obs_noise=rs_noise,
            recommendation_weight=rec_weight,
        )
        for (
            seed,
            (mu, sigma),
            alg,
            util,
            (no_schools, cap, no_students, rec_size),
            structure,
            rs_noise,
            rec_weight,
        ) in grid
    ]


def find_equilibria(
    config: SimulationConfig | None = None,
    granularity_level: float = 0.1,
    no_seeds: int = 20,
    output_path: str | Path | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> pd.DataFrame:
    """Best-response dynamics over school misbehaviour levels.

    Each school in turn tests all misbehaviour levels in ``[0, 1]`` at step
    ``granularity_level`` across ``no_seeds`` random seeds and adopts a strictly
    better level (beyond combined standard deviations) if one exists.
    """
    base_config = config if config is not None else SimulationConfig()
    no_schools = base_config.no_schools

    cols = ["round", "deciding_agent", "strategy", "seed", "best_str", "welfare"]
    cols.extend(f"utility_{s}" for s in range(no_schools))
    cols.extend(f"welfare{a.id()}" for a in base_config.all_attr_types)
    records: dict[str, list[Any]] = {c: [] for c in cols}

    def finalize() -> pd.DataFrame:
        df = pd.DataFrame(data=records)
        if output_path is not None:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target)
        return df

    misbehaviour: list[float] = [0.0 for _ in range(no_schools)]

    def to_strategies(levels: list[float]) -> list[tuple[str, float]]:
        return [
            ("best_for_student", lvl) if lvl == 0.0 else ("best_for_cheap", lvl)
            for lvl in levels
        ]

    alternatives = [
        float(np.round(lvl, 2)) for lvl in np.arange(0.0, 1.00001, granularity_level)
    ]
    max_no_rounds = len(alternatives) * 3
    selected_seeds = seeds[:no_seeds]

    round_no = 0
    somebody_deviated = True
    while somebody_deviated:
        somebody_deviated = False

        for agent_idx in range(no_schools):
            round_no += 1
            if round_no > max_no_rounds:
                return finalize()

            aggregate_results: dict[float, tuple[float, float]] = {}
            original_level = misbehaviour[agent_idx]
            round_start_idx = len(records["strategy"])

            for level in alternatives:
                misbehaviour[agent_idx] = level
                utilities: list[float] = []

                for rand_seed in selected_seeds:
                    run_cfg = replace(base_config, random_seed_no=int(rand_seed))
                    res = Simulation(run_cfg).simulate(
                        given_strategies=to_strategies(misbehaviour)
                    )

                    records["round"].append(round_no)
                    records["deciding_agent"].append(agent_idx)
                    records["strategy"].append(level)
                    for s in range(no_schools):
                        records[f"utility_{s}"].append(res["utility"][s])
                    utilities.append(float(res["utility"][agent_idx]))
                    records["seed"].append(int(rand_seed))
                    records["best_str"].append(False)

                    cap = base_config.school_capacity
                    mean_welfare = float(
                        np.mean([np.mean(res["welfare"][s]) / cap for s in range(no_schools)])
                    )
                    records["welfare"].append(mean_welfare)

                    for attr_type in base_config.all_attr_types:
                        total_w = 0.0
                        total_n = 0
                        for s in range(no_schools):
                            for entry in res[f"welfare{attr_type.id()}"][s]:
                                if entry is not None and entry != -1:
                                    total_w += entry[0] * entry[1]
                                    total_n += entry[1]
                        records[f"welfare{attr_type.id()}"].append(
                            total_w / total_n if total_n > 0 else 0.0
                        )

                aggregate_results[level] = (float(np.mean(utilities)), float(np.std(utilities)))

            best_level = original_level
            best_utility = aggregate_results[original_level][0]
            orig_mean, orig_std = aggregate_results[original_level]
            for level in alternatives:
                lvl_mean, lvl_std = aggregate_results[level]
                if abs(lvl_mean - orig_mean) > lvl_std + orig_std and lvl_mean > best_utility:
                    best_utility = lvl_mean
                    best_level = level

            for idx in range(round_start_idx, len(records["strategy"])):
                if records["strategy"][idx] == best_level:
                    records["best_str"][idx] = True

            if best_level != original_level:
                somebody_deviated = True

            misbehaviour[agent_idx] = best_level

    return finalize()
