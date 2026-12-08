"""Simulation runner, batch execution, equilibrium search, and experiment grid generation."""

from __future__ import annotations

import itertools
import re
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
    """Runs a single market simulation from a ``SimulationConfig`` or CSV file."""

    def __init__(
        self,
        file_name: str | Path | None = None,
        config: SimulationConfig | None = None,
    ) -> None:
        self.file_name: Path | None = Path(file_name) if file_name is not None else None
        self.config: SimulationConfig | None = config
        self.results: pd.DataFrame | None = None

    def get_sim_no(self) -> str:
        """Extract the numeric simulation index from ``file_name``, if present."""
        if self.file_name is None:
            return ""
        numbers = re.findall(r"\d+", self.file_name.name)
        return numbers[0] if numbers else ""

    def read_config(self) -> SimulationConfig:
        """Load ``SimulationConfig`` from ``file_name``."""
        if self.file_name is None:
            raise ValueError("Cannot read config without file_name")
        self.config = SimulationConfig.from_csv(self.file_name)
        return self.config

    def simulate(
        self,
        given_strategies: list[tuple[str, float]] | None = None,
        read_config: bool = True,
    ) -> pd.DataFrame:
        """Run the simulation and return the per-school results DataFrame.

        Parameters
        ----------
        given_strategies:
            Optional list of ``(strategy_name, misbehaviour_pct)`` pairs, one per school.
            When omitted, school strategies are parsed from ``config.market_structure``.
        read_config:
            If True and ``file_name`` is set, reload config from disk before running.
        """
        if read_config and self.file_name is not None:
            config = self.read_config()
        elif self.config is not None:
            config = self.config
        else:
            raise ValueError("Simulation requires either a config or a file_name")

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

    def read(self, load_results: bool = True) -> None:
        """Load config (and optionally saved run CSV results) for a previously run simulation."""
        self.read_config()
        if load_results and self.file_name is not None:
            run_path = self.file_name.parent / f"run{self.get_sim_no()}.csv"
            self.results = pd.read_csv(run_path)

    def plot_eval_attribute_distribution(
        self,
        n: int,
        rng: np.random.RandomState | None = None,
    ) -> plt.Axes:
        """Sample ``n`` student attributes and plot a histogram of their evaluation scores."""
        if self.config is None:
            raise ValueError("Config must be loaded before plotting")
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


def run_sim(
    file_name: str | Path = Path("Simulation_results") / "config.csv",
    output_dir: str | Path | None = None,
) -> Path:
    """Run one simulation from a config CSV and save its results to ``run<no>.csv``."""
    config_path = Path(file_name)
    sim = Simulation(config_path)
    results = sim.simulate()

    dest_dir = Path(output_dir) if output_dir is not None else config_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    save_path = dest_dir / f"run{sim.get_sim_no()}.csv"
    results.to_csv(save_path)
    return save_path


def run_sims(
    file_name_configs: str | Path = Path("Simulation_results") / "file_names1.txt",
) -> list[Path]:
    """Run all config CSVs listed in ``file_name_configs``."""
    manifest = Path(file_name_configs)
    saved_paths: list[Path] = []
    with manifest.open(mode="r", encoding="utf-8") as infile:
        for line in infile:
            entry = line.strip()
            if entry:
                saved_paths.append(run_sim(Path(entry)))
    return saved_paths


def find_equilibria(
    granularity_level: float = 0.1,
    file_name: str | Path = "config.csv",
    no_seeds: int = 20,
    output_path: str | Path | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> pd.DataFrame:
    """Best-response dynamics over school misbehaviour levels.

    Each school in turn tests all misbehaviour levels in ``[0, 1]`` at step
    ``granularity_level`` across ``no_seeds`` random seeds and adopts a strictly
    better level (beyond combined standard deviations) if one exists.
    """
    sim = Simulation(file_name)
    config = sim.read_config()
    no_schools = config.no_schools

    cols = ["round", "deciding_agent", "strategy", "seed", "best_str", "welfare"]
    cols.extend(f"utility_{s}" for s in range(no_schools))
    cols.extend(f"welfare{a.id()}" for a in config.all_attr_types)
    records: dict[str, list[Any]] = {c: [] for c in cols}

    def save_df() -> pd.DataFrame:
        df = pd.DataFrame(data=records)
        target = (
            Path(output_path)
            if output_path is not None
            else Path(f"best_response{sim.get_sim_no()}.csv")
        )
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
                return save_df()

            aggregate_results: dict[float, tuple[float, float]] = {}
            original_level = misbehaviour[agent_idx]
            round_start_idx = len(records["strategy"])

            for level in alternatives:
                misbehaviour[agent_idx] = level
                utilities: list[float] = []

                for rand_seed in selected_seeds:
                    config.random_seed_no = int(rand_seed)
                    res = sim.simulate(
                        given_strategies=to_strategies(misbehaviour),
                        read_config=False,
                    )

                    records["round"].append(round_no)
                    records["deciding_agent"].append(agent_idx)
                    records["strategy"].append(level)
                    for s in range(no_schools):
                        records[f"utility_{s}"].append(res["utility"][s])
                    utilities.append(float(res["utility"][agent_idx]))
                    records["seed"].append(int(rand_seed))
                    records["best_str"].append(False)

                    cap = config.school_capacity
                    mean_welfare = float(
                        np.mean([np.mean(res["welfare"][s]) / cap for s in range(no_schools)])
                    )
                    records["welfare"].append(mean_welfare)

                    for attr_type in config.all_attr_types:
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

    return save_df()


def configs_ve() -> tuple[dict[str, Any], dict[int, list[list[Any]]], list[list[str]]]:
    """Return the fixed and varying parameter grids for the paper's virtual experiments."""
    base_config: dict[str, Any] = {
        "no_eval_attributes": 1,
        "scale_eval_attributes": 5,
        "eval_criteria": "sum",
        "cheap_bound": -1,
        "no_known_schools": 1,
        "school_attribute_values": "all_max",
        "no_years": 100,
        "recommendation_strategy": "KNN",
        "student_obs_noise": 0.05,
    }

    changing_var_lists: list[list[str]] = [
        ["random_seed_no"],
        ["mu", "sigma"],
        ["matching_algorithm"],
        ["utility_composition"],
        ["no_schools", "school_capacity", "no_students", "rec_size"],
        ["market_structure"],
        ["rs_obs_noise"],
        ["no_years_rs"],
        ["recommendation_weight"],
        ["alpha"],
        ["misbehaviour_%"],
        ["k"],
    ]

    changing: dict[int, list[list[Any]]] = {
        0: [[s] for s in DEFAULT_SEEDS],
        1: [[3.2, 3], [3.2, 0.65], [1, 3]],
        2: [["SD-random"], ["Boston-random"], ["DA-random"], ["SD-by_result"]],
        3: [["pos_min"], ["neg_min"]],
        4: [[10, 20, 200, 10], [10, 5, 200, 10], [10, 80, 200, 10]],
        5: [
            ["all-best_for_student-one-best_for_cheap"],
            ["all-best_for_student-one-best_for_student"],
        ],
        6: [[0.0005], [0.5], [1.5]],
        7: [[3]],
        8: [[1], [0.5]],
        9: [[0.95]],
        10: [[0.04]],
        11: [[3]],
    }

    return base_config, changing, changing_var_lists


def generate_config_csvs(
    base_config: dict[str, Any],
    changing: dict[int, list[list[Any]]],
    var_lists: list[list[str]],
    path: str | Path = "Simulation_results",
    no_folders: int = 1,
    start_config_no: int = -1,
) -> int:
    """Write a Cartesian product of config CSVs and split manifests across ``no_folders`` files."""
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)

    option_lists = [changing[i] for i in range(len(var_lists))]
    config_no = start_config_no

    for combo in itertools.product(*option_lists):
        params = dict(base_config)
        for var_names, values in zip(var_lists, combo, strict=True):
            for var_name, value in zip(var_names, values, strict=True):
                params[var_name] = value

        config_no += 1
        cfg_path = out_dir / f"config{config_no}.csv"
        with cfg_path.open(mode="w", encoding="utf-8", newline="") as f:
            for key, value in params.items():
                f.write(f"{key},{value}\n")

    next_no = config_no + 1
    for folder_idx in range(no_folders):
        manifest_path = out_dir / f"file_names{folder_idx + 1}.txt"
        with manifest_path.open(mode="w", encoding="utf-8") as f:
            for j in range(start_config_no + 1, next_no):
                if j % no_folders == folder_idx:
                    f.write(f"{out_dir / f'config{j}.csv'}\n")

    return next_no
