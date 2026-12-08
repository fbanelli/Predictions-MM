"""End-to-end tests for Simulation, batch runners, equilibrium search, and analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predictions_mm.analysis import collect_utility_dataframe, read_best_response_data, read_sims
from predictions_mm.config import SimulationConfig
from predictions_mm.simulation import (
    Simulation,
    configs_ve,
    find_equilibria,
    generate_config_csvs,
    run_sim,
    run_sims,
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
    res1 = Simulation(config=cfg).simulate()
    res2 = Simulation(config=cfg).simulate()
    actual_next = np.random.random()

    assert actual_next == pytest.approx(expected_next)
    assert len(res1) == cfg.no_schools
    assert res1["utility"].tolist() == pytest.approx(res2["utility"].tolist())
    assert res1["strategy"].tolist() == ["best_for_student", "best_for_student", "best_for_cheap"]


def test_simulation_given_strategies():
    cfg = _small_config(no_schools=2, school_capacity=6, no_students=12, rec_size=2)
    res = Simulation(config=cfg).simulate(
        given_strategies=[("standard", 0.0), ("best_for_cheap", 0.5)]
    )
    assert res["strategy"].tolist() == ["standard", "best_for_cheap"]


def test_generate_and_run_batch_sims(tmp_path: Path):
    base = _small_config().to_dict(csv_keys=True)
    changing = {0: [[11], [22]], 1: [["DA-random"], ["SD-random"]]}
    var_lists = [["random_seed_no"], ["matching_algorithm"]]

    total = generate_config_csvs(base, changing, var_lists, path=tmp_path, no_folders=2)
    assert total == 4

    saved1 = run_sims(tmp_path / "file_names1.txt")
    saved2 = run_sims(tmp_path / "file_names2.txt")
    assert len(saved1) + len(saved2) == 4
    for p in saved1 + saved2:
        assert p.exists()

    sims = read_sims(total, path=tmp_path)
    assert len(sims) == 4
    df = collect_utility_dataframe(sims)
    assert len(df) == 4
    assert set(df["Matching algorithm"]) == {"DA", "RSD"}


def test_run_sim_single_file(tmp_path: Path):
    cfg_path = tmp_path / "config7.csv"
    _small_config().to_csv(cfg_path)
    out = run_sim(cfg_path)
    assert out == tmp_path / "run7.csv"
    assert out.exists()
    loaded = pd.read_csv(out)
    assert len(loaded) == 3


def test_find_equilibria_and_analysis(tmp_path: Path):
    cfg_path = tmp_path / "config0.csv"
    _small_config(no_schools=2, school_capacity=6, no_students=12, rec_size=2, no_years=4).to_csv(
        cfg_path
    )
    out_csv = tmp_path / "best_response0.csv"
    df = find_equilibria(
        granularity_level=0.5,
        file_name=cfg_path,
        no_seeds=2,
        output_path=out_csv,
    )
    assert out_csv.exists()
    assert not df.empty
    assert df["best_str"].any()

    # Every recorded round must mark exactly no_seeds rows as best_str
    for _, grp in df.groupby("round"):
        assert int(grp["best_str"].sum()) == 2

    trajectory = read_best_response_data(out_csv)
    assert len(trajectory) >= 1


def test_configs_ve_structure():
    base, changing, var_lists = configs_ve()
    assert len(changing) == len(var_lists)
    assert "no_years" in base
