"""End-to-end tests for Simulation, experiment sweeps, equilibrium search, and analysis."""

from pathlib import Path

import numpy as np
import pytest

from predictions_mm.analysis import collect_utility_dataframe, read_best_response_data
from predictions_mm.config import SimulationConfig
from predictions_mm.simulation import (
    Simulation,
    find_equilibria,
    paper_experiment_configs,
    run_experiments,
)


def _small_config(**overrides) -> SimulationConfig:
    defaults = dict(
        no_schools=3,
        school_capacity=4,
        no_students=12,
        no_years=5,
        no_years_rs=2,
        rec_size=3,
        k=2,
        random_seed_no=42,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def test_simulation_reproducibility_and_no_global_rng_mutation():
    np.random.seed(999)
    expected_next = np.random.random()

    np.random.seed(999)
    cfg = _small_config()
    res1 = Simulation(cfg).simulate()
    res2 = Simulation(cfg).simulate()
    actual_next = np.random.random()

    assert actual_next == pytest.approx(expected_next)
    assert len(res1) == cfg.no_schools
    assert res1["utility"].tolist() == pytest.approx(res2["utility"].tolist())
    assert res1["strategy"].tolist() == ["best_for_student", "best_for_student", "best_for_cheap"]


def test_simulation_given_strategies():
    cfg = _small_config(no_schools=2, school_capacity=6, no_students=12, rec_size=2)
    res = Simulation(cfg).simulate(
        given_strategies=[("standard", 0.0), ("best_for_cheap", 0.5)]
    )
    assert res["strategy"].tolist() == ["standard", "best_for_cheap"]


def test_run_experiments_and_collect_utility():
    configs = [
        _small_config(random_seed_no=11, matching_algorithm="DA-random"),
        _small_config(random_seed_no=22, matching_algorithm="DA-random"),
        _small_config(random_seed_no=11, matching_algorithm="SD-random"),
        _small_config(random_seed_no=22, matching_algorithm="SD-random"),
    ]
    sims = run_experiments(configs)
    assert len(sims) == 4
    df = collect_utility_dataframe(sims)
    assert len(df) == 4
    assert set(df["Matching algorithm"]) == {"DA", "RSD"}

    filtered = collect_utility_dataframe(sims, fixed_pars={"matching_algorithm": "DA-random"})
    assert len(filtered) == 2


def test_find_equilibria_in_memory_and_csv(tmp_path: Path):
    cfg = _small_config(no_schools=2, school_capacity=6, no_students=12, rec_size=2, no_years=4)
    out_csv = tmp_path / "best_response.csv"
    df = find_equilibria(
        config=cfg,
        granularity_level=0.5,
        no_seeds=2,
        output_path=out_csv,
    )
    assert out_csv.exists()
    assert not df.empty
    assert df["best_str"].any()

    # Every recorded round must mark exactly no_seeds rows as best_str
    for _, grp in df.groupby("round"):
        assert int(grp["best_str"].sum()) == 2

    trajectory_from_df = read_best_response_data(df)
    trajectory_from_csv = read_best_response_data(out_csv)
    assert len(trajectory_from_df) >= 1
    assert len(trajectory_from_df) == len(trajectory_from_csv)


def test_paper_experiment_configs():
    cfgs = paper_experiment_configs(seeds=(97,))
    # 1 seed * 3 (mu, sigma) * 4 algs * 2 utility * 3 caps * 2 structures * 3 rs_noise * 2 weights
    assert len(cfgs) == 3 * 4 * 2 * 3 * 2 * 3 * 2
    assert all(isinstance(c, SimulationConfig) for c in cfgs)
