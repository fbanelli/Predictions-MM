"""Tests for recommender system strategies."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import RecommenderConfig, RecommenderStrategy, SimulationConfig
from predictions_mm.model import School
from predictions_mm.policy import BaselinePolicy, TruthfulPolicy
from predictions_mm.recommender import predict_school_outcome, recommend_for_student


def _setup_school(cfg: SimulationConfig) -> School:
    school = School(cfg)
    school.attr = Attributes([5.0])
    school.set_policy(TruthfulPolicy())
    school.prestige = 4.5
    school.history = {
        0: {Attributes([2.0]): (4.0, 3), Attributes([5.0]): (5.0, 2)},
        1: {Attributes([3.0]): (4.5, 1)},
        2: {},
    }
    return school


@pytest.mark.parametrize("strategy", ["knn", "knn_plus", "default", "perfect_info", "default_old"])
def test_all_recommender_strategies_return_valid_scores(strategy: RecommenderStrategy):
    cfg = SimulationConfig(
        num_schools=3,
        recommender=RecommenderConfig(
            strategy=strategy,
            k=3,
            rec_size=2,
            noise=0.01,
        ),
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
    cfg = SimulationConfig(recommender=RecommenderConfig(strategy="perfect_info", noise=0.0))
    school = _setup_school(cfg)
    school.set_policy(BaselinePolicy())
    st_attr = Attributes([2.0])

    pred = predict_school_outcome(st_attr, school, cfg, year_no=0, rng=np.random.RandomState(0))
    assert pred == pytest.approx(2.0)


def test_default_old_interpolation_without_exact_match():
    cfg = SimulationConfig(
        recommender=RecommenderConfig(strategy="default_old", history_years=2)
    )
    school = School(cfg)
    school.prestige = 4.0
    school.history = {
        0: {Attributes([1.0]): (2.0, 1), Attributes([4.0]): (4.0, 1)},
        1: {},
    }
    # Student [2.0] has closest below [1.0] (2.0) and closest above [4.0] (4.0)
    pred = predict_school_outcome(
        Attributes([2.0]), school, cfg, year_no=0, rng=np.random.RandomState(0)
    )
    assert pred == pytest.approx(3.0)
