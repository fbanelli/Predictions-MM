"""Tests for recommender system strategies."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import SimulationConfig
from predictions_mm.model import School
from predictions_mm.recommender import predict_school_outcome, recommend_for_student


def _setup_school(cfg: SimulationConfig) -> School:
    school = School(cfg)
    school.attr = Attributes([5.0])
    school.strategy = "best_for_student"
    school.prestige = 4.5
    school.history = {
        0: {Attributes([2.0]): [4.0, 3], Attributes([5.0]): [5.0, 2]},
        1: {Attributes([3.0]): [4.5, 1]},
        2: {},
    }
    return school


@pytest.mark.parametrize("strategy", ["KNN", "KNN+", "default", "perfect_info", "default_old"])
def test_all_recommender_strategies_return_valid_scores(strategy: str):
    cfg = SimulationConfig(
        no_schools=3,
        rec_size=2,
        recommendation_strategy=strategy,
        k=3,
        rs_obs_noise=0.01,
    )
    schools = [_setup_school(cfg) for _ in range(3)]
    st_attr = Attributes([2.0])
    rng = np.random.RandomState(0)

    pred = predict_school_outcome(st_attr, schools[0], cfg, year_no=2, rng=rng)
    assert 0.0 <= pred <= cfg.max_eval_score

    # Already known school (index 2) must always be included in the returned dict
    recs = recommend_for_student(st_attr, {2: 3.0}, schools, cfg, year_no=2, rng=rng)
    assert 2 in recs
    assert len(recs) >= 2


def test_perfect_info_matches_school_decision():
    cfg = SimulationConfig(recommendation_strategy="perfect_info", rs_obs_noise=0.0)
    school = _setup_school(cfg)
    school.strategy = "standard"
    st_attr = Attributes([2.0])

    pred = predict_school_outcome(st_attr, school, cfg, year_no=0, rng=np.random.RandomState(0))
    assert pred == pytest.approx(2.0)


def test_default_old_interpolation_without_exact_match():
    cfg = SimulationConfig(recommendation_strategy="default_old", no_years_rs=2)
    school = School(cfg)
    school.prestige = 4.0
    school.history = {
        0: {Attributes([1.0]): [2.0, 1], Attributes([4.0]): [4.0, 1]},
        1: {},
    }
    # Student with [2.0] has closest below [1.0] (outcome 2.0) and closest above [4.0] (outcome 4.0)
    pred = predict_school_outcome(
        Attributes([2.0]), school, cfg, year_no=0, rng=np.random.RandomState(0)
    )
    assert pred == pytest.approx(3.0)


def test_unknown_recommender_strategy_raises():
    cfg = SimulationConfig(recommendation_strategy="nonexistent")
    school = _setup_school(cfg)
    with pytest.raises(ValueError):
        predict_school_outcome(
            Attributes([2.0]), school, cfg, year_no=0, rng=np.random.RandomState(0)
        )
