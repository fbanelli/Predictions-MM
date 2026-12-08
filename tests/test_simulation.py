"""End-to-end tests for Simulation, SimulationResult, sweeps, equilibrium search, and analysis."""

from pathlib import Path

import numpy as np
import pytest

from predictions_mm.analysis import collect_utility_dataframe, read_best_response_data
from predictions_mm.config import (
    MatchingConfig,
    RecommenderConfig,
    SimulationConfig,
)
from predictions_mm.policy import BaselinePolicy, ThresholdAttackPolicy
from predictions_mm.simulation import (
    Simulation,
    SimulationResult,
    find_equilibria,
    paper_experiment_configs,
    run_experiments,
)


def _small_config(**overrides) -> SimulationConfig:
    defaults = dict(
        num_schools=3,
        school_capacity=4,
        num_students=12,
        num_years=5,
        seed=42,
        recommender=RecommenderConfig(history_years=2, rec_size=3, k=2),
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def test_simulation_reproducibility_and_tidy_result():
    np.random.seed(999)
    expected_next = np.random.random()

    np.random.seed(999)
    cfg = _small_config()
    res1 = Simulation(cfg).simulate()
    res2 = Simulation(cfg).simulate()
    actual_next = np.random.random()

    assert isinstance(res1, SimulationResult)
    assert actual_next == pytest.approx(expected_next)

    # schools table: 1 row per school
    assert len(res1.schools) == cfg.num_schools
    assert res1.schools["utility"].tolist() == pytest.approx(res2.schools["utility"].tolist())
    assert res1.schools["strategy"].tolist() == ["truthful", "truthful", "strategic"]

    # yearly table: 1 row per (year, school_id), no list-valued cells
    assert len(res1.yearly) == cfg.num_years * cfg.num_schools
    assert res1.yearly["num_students"].sum() == cfg.num_years * cfg.num_students
    assert (res1.yearly["welfare"] >= 0.0).all()

    # welfare_by_type table: tidy long format
    assert not res1.welfare_by_type.empty
    assert res1.welfare_by_type["count"].sum() == cfg.num_years * cfg.num_students


def test_simulation_empty_school_year_records_cleanly():
    # 1 student, 3 schools -> 2 schools get 0 students every year
    cfg = _small_config(
        num_schools=3,
        school_capacity=2,
        num_students=1,
        num_years=3,
        recommender=RecommenderConfig(history_years=2, rec_size=3, k=1),
    )
    res = Simulation(cfg).simulate()
    empty_rows = res.yearly[res.yearly["num_students"] == 0]
    assert len(empty_rows) == 6
    assert (empty_rows["welfare"] == 0.0).all()
    assert (empty_rows["utility_truthful"] == 0.0).all()
    assert empty_rows["mean_welfare"].isna().all()
    assert empty_rows["average_student_score"].isna().all()


def test_simulation_given_policies():
    cfg = _small_config(
        num_schools=2,
        school_capacity=6,
        num_students=12,
        recommender=RecommenderConfig(history_years=2, rec_size=2, k=2),
    )
    res = Simulation(cfg).simulate(
        policies=[BaselinePolicy(), ThresholdAttackPolicy(attack_level=0.5)]
    )
    assert res.schools["strategy"].tolist() == ["baseline", "strategic"]
    assert res.schools["attack_level"].tolist() == pytest.approx([0.0, 0.5])


def test_run_experiments_and_collect_utility():
    configs = [
        _small_config(seed=11, matching=MatchingConfig("da", "random")),
        _small_config(seed=22, matching=MatchingConfig("da", "random")),
        _small_config(seed=11, matching=MatchingConfig("sd", "random")),
        _small_config(seed=22, matching=MatchingConfig("sd", "random")),
    ]
    results = run_experiments(configs)
    assert len(results) == 4
    df = collect_utility_dataframe(results)
    assert len(df) == 4
    assert set(df["Matching algorithm"]) == {"DA", "RSD"}

    filtered = collect_utility_dataframe(results, fixed_pars={"matching.mechanism": "da"})
    assert len(filtered) == 2


def test_find_equilibria_in_memory_and_csv(tmp_path: Path):
    cfg = _small_config(
        num_schools=2,
        school_capacity=6,
        num_students=12,
        num_years=4,
        recommender=RecommenderConfig(history_years=2, rec_size=2, k=2),
    )
    out_csv = tmp_path / "best_response.csv"
    df = find_equilibria(
        config=cfg,
        granularity_level=0.5,
        num_seeds=2,
        output_path=out_csv,
    )
    assert out_csv.exists()
    assert not df.empty
    assert df["best_str"].any()

    # Every recorded round must mark exactly num_seeds rows as best_str
    for _, grp in df.groupby("round"):
        assert int(grp["best_str"].sum()) == 2

    trajectory_from_df = read_best_response_data(df)
    trajectory_from_csv = read_best_response_data(out_csv)
    assert len(trajectory_from_df) >= 1
    assert len(trajectory_from_df) == len(trajectory_from_csv)


def test_paper_experiment_configs():
    cfgs = paper_experiment_configs(seeds=(97,))
    # 1 seed * 3 (mu, sigma) * 4 algs * 2 utility * 3 caps * 2 structures * 3 rs_noise * 2 trusts
    assert len(cfgs) == 3 * 4 * 2 * 3 * 2 * 3 * 2
    assert all(isinstance(c, SimulationConfig) for c in cfgs)
