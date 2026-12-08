"""Simulation runner, tidy results container, experiment sweeps, and equilibrium search."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .attributes import Attributes
from .config import (
    InteractionConfig,
    MatchingConfig,
    RecommenderConfig,
    SimulationConfig,
)
from .model import Market
from .policy import SchoolPolicy, ThresholdAttackPolicy, TruthfulPolicy

DEFAULT_SEEDS: tuple[int, ...] = (
    97, 9301, 1807, 2184, 4089, 2695, 3807, 1608, 2318, 3240,
    2700, 9358, 3794, 8381, 962, 9570, 8114, 9371, 9455, 7397,
)

_WELFARE_BY_TYPE_COLS = ["year", "school_id", "attr_id", "attr_score", "outcome", "count"]


@dataclass(frozen=True)
class SimulationResult:
    """Tidy outputs of a single market simulation.

    Attributes
    ----------
    config:
        The ``SimulationConfig`` used for this run.
    schools:
        One row per school: ``school_id``, ``strategy``, ``attack_level``,
        ``attributes``, ``utility``, ``final_prestige``.
    yearly:
        One row per ``(year, school_id)``: ``year``, ``school_id``, ``strategy``,
        ``num_students``, ``welfare``, ``mean_welfare``, ``utility``,
        ``utility_baseline``, ``utility_truthful``, ``utility_strategic``,
        ``average_student_score``.
    welfare_by_type:
        One row per ``(year, school_id, attr_id)`` observed: ``year``, ``school_id``,
        ``attr_id``, ``attr_score``, ``outcome``, ``count``.
    """

    config: SimulationConfig
    schools: pd.DataFrame
    yearly: pd.DataFrame
    welfare_by_type: pd.DataFrame


def _default_policies(config: SimulationConfig) -> list[SchoolPolicy]:
    """Build default per-school policies from ``config.interaction``."""
    num_truthful = config.num_schools - config.interaction.num_strategic_schools
    policies: list[SchoolPolicy] = []
    for idx in range(config.num_schools):
        if idx < num_truthful:
            policies.append(TruthfulPolicy())
        else:
            policies.append(
                ThresholdAttackPolicy(
                    attack_level=config.interaction.attack_level,
                    cheap_bound=config.interaction.cheap_bound,
                )
            )
    return policies


class Simulation:
    """Runs a single market simulation from a ``SimulationConfig``."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config: SimulationConfig = config if config is not None else SimulationConfig()
        self.results: SimulationResult | None = None

    def simulate(
        self,
        policies: Sequence[SchoolPolicy] | None = None,
    ) -> SimulationResult:
        """Run the simulation and return a tidy ``SimulationResult``.

        Parameters
        ----------
        policies:
            Optional sequence of ``SchoolPolicy`` instances, one per school.
            When omitted, the last ``config.interaction.num_strategic_schools``
            schools use ``ThresholdAttackPolicy`` and the rest use ``TruthfulPolicy``.
        """
        config = self.config
        rng = np.random.RandomState(config.seed)
        market = Market(config, rng=rng)
        market.generate()

        active_policies = list(policies) if policies is not None else _default_policies(config)
        if len(active_policies) != len(market.schools):
            raise ValueError(
                f"Expected {len(market.schools)} policies, got {len(active_policies)}"
            )
        for school, policy in zip(market.schools, active_policies, strict=True):
            school.set_policy(policy)

        for year in range(config.num_years):
            market.iterate_once(year)

        schools_df = pd.DataFrame(
            [
                {
                    "school_id": s.id,
                    "strategy": s.strategy,
                    "attack_level": s.attack_level,
                    "attributes": tuple(s.attr.eval.tolist()),
                    "utility": s.utility,
                    "final_prestige": s.prestige,
                }
                for s in market.schools
            ]
        )

        yearly_rows = [row for s in market.schools for row in s.yearly_records]
        yearly_df = pd.DataFrame(yearly_rows).sort_values(
            ["year", "school_id"], ignore_index=True
        )

        wbt_rows = [row for s in market.schools for row in s.welfare_by_type_records]
        if wbt_rows:
            welfare_by_type_df = pd.DataFrame(wbt_rows).sort_values(
                ["year", "school_id", "attr_id"], ignore_index=True
            )
        else:
            welfare_by_type_df = pd.DataFrame(columns=_WELFARE_BY_TYPE_COLS)

        self.results = SimulationResult(
            config=config,
            schools=schools_df,
            yearly=yearly_df,
            welfare_by_type=welfare_by_type_df,
        )
        return self.results

    def plot_eval_attribute_distribution(
        self,
        n: int,
        rng: np.random.RandomState | None = None,
    ) -> plt.Axes:
        """Sample ``n`` student attributes and plot a histogram of their evaluation scores."""
        gen = rng if rng is not None else np.random.RandomState(self.config.seed)
        scores = [
            Attributes.sample(
                self.config.num_attributes,
                self.config.attribute_scale,
                self.config.student_mu,
                self.config.student_sigma,
                gen,
            ).eval_score()
            for _ in range(n)
        ]
        _, ax = plt.subplots()
        ax.hist(scores)
        return ax


def run_experiments(configs: list[SimulationConfig]) -> list[SimulationResult]:
    """Run a batch of simulations in memory and return their ``SimulationResult`` objects."""
    return [Simulation(cfg).simulate() for cfg in configs]


def paper_experiment_configs(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> list[SimulationConfig]:
    """Build the parameter sweep of ``SimulationConfig`` instances from the paper."""
    base = SimulationConfig(
        num_attributes=1,
        attribute_scale=5,
        num_known_schools=1,
        num_years=100,
        student_obs_noise=0.05,
    )

    matching_options = [
        MatchingConfig(mechanism="sd", priority="random"),
        MatchingConfig(mechanism="boston", priority="random"),
        MatchingConfig(mechanism="da", priority="random"),
        MatchingConfig(mechanism="sd", priority="by_result"),
    ]

    grid = itertools.product(
        seeds,
        [(3.2, 3.0), (3.2, 0.65), (1.0, 3.0)],
        matching_options,
        [False, True],
        [(10, 20, 200, 10), (10, 5, 200, 10), (10, 80, 200, 10)],
        [1, 0],
        [0.0005, 0.5, 1.5],
        [1.0, 0.5],
    )

    return [
        replace(
            base,
            seed=seed,
            student_mu=mu,
            student_sigma=sigma,
            num_schools=num_schools,
            school_capacity=cap,
            num_students=num_students,
            matching=matching_cfg,
            recommender=RecommenderConfig(
                strategy="knn",
                history_years=3,
                k=3,
                rec_size=rec_size,
                noise=rs_noise,
                trust=trust,
            ),
            interaction=InteractionConfig(
                cost_factor=0.95,
                negative_utility=neg_util,
                baseline_outcome="min",
                cheap_bound=None,
                attack_level=0.04,
                num_strategic_schools=num_strategic,
                school_attributes="all_max",
            ),
        )
        for (
            seed,
            (mu, sigma),
            matching_cfg,
            neg_util,
            (num_schools, cap, num_students, rec_size),
            num_strategic,
            rs_noise,
            trust,
        ) in grid
    ]


def find_equilibria(
    config: SimulationConfig | None = None,
    granularity_level: float = 0.1,
    num_seeds: int = 20,
    output_path: str | Path | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> pd.DataFrame:
    """Best-response dynamics over school attack levels ``l in [0, 1]``.

    Each school in turn tests all attack levels in ``[0, 1]`` at step
    ``granularity_level`` across ``num_seeds`` random seeds and adopts a strictly
    better level (beyond combined standard deviations) if one exists.
    """
    base_config = config if config is not None else SimulationConfig()
    num_schools = base_config.num_schools

    cols = ["round", "deciding_agent", "strategy", "seed", "best_str", "welfare"]
    cols.extend(f"utility_{s}" for s in range(num_schools))
    cols.extend(f"welfare{a.id()}" for a in base_config.all_attr_types)
    records: dict[str, list[Any]] = {c: [] for c in cols}

    def finalize() -> pd.DataFrame:
        df = pd.DataFrame(data=records)
        if output_path is not None:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target)
        return df

    attack_levels: list[float] = [0.0 for _ in range(num_schools)]

    def to_policies(levels: list[float]) -> list[SchoolPolicy]:
        return [
            TruthfulPolicy()
            if lvl == 0.0
            else ThresholdAttackPolicy(
                attack_level=lvl,
                cheap_bound=base_config.interaction.cheap_bound,
            )
            for lvl in levels
        ]

    alternatives = [
        float(np.round(lvl, 2)) for lvl in np.arange(0.0, 1.00001, granularity_level)
    ]
    max_num_rounds = len(alternatives) * 3
    selected_seeds = seeds[:num_seeds]

    round_no = 0
    somebody_deviated = True
    while somebody_deviated:
        somebody_deviated = False

        for agent_idx in range(num_schools):
            round_no += 1
            if round_no > max_num_rounds:
                return finalize()

            aggregate_results: dict[float, tuple[float, float]] = {}
            original_level = attack_levels[agent_idx]
            round_start_idx = len(records["strategy"])

            for level in alternatives:
                attack_levels[agent_idx] = level
                utilities: list[float] = []

                for rand_seed in selected_seeds:
                    run_cfg = replace(base_config, seed=int(rand_seed))
                    res = Simulation(run_cfg).simulate(policies=to_policies(attack_levels))

                    records["round"].append(round_no)
                    records["deciding_agent"].append(agent_idx)
                    records["strategy"].append(level)
                    for s in range(num_schools):
                        records[f"utility_{s}"].append(float(res.schools["utility"].iloc[s]))
                    utilities.append(float(res.schools["utility"].iloc[agent_idx]))
                    records["seed"].append(int(rand_seed))
                    records["best_str"].append(False)

                    cap = base_config.school_capacity
                    records["welfare"].append(float(res.yearly["welfare"].mean() / cap))

                    wbt = res.welfare_by_type
                    for attr_type in base_config.all_attr_types:
                        sub = wbt[wbt["attr_id"] == attr_type.id()]
                        total_n = int(sub["count"].sum())
                        mean_w = (
                            float((sub["outcome"] * sub["count"]).sum() / total_n)
                            if total_n > 0
                            else 0.0
                        )
                        records[f"welfare{attr_type.id()}"].append(mean_w)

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

            attack_levels[agent_idx] = best_level

    return finalize()
