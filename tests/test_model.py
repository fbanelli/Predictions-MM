"""Tests for Attributes, Student, School, and Market."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import InteractionConfig, RecommenderConfig, SimulationConfig
from predictions_mm.model import Market, School, Student


def test_attributes_operations():
    a = Attributes([1, 3])
    b = Attributes([2, 3])
    c = Attributes([1, 3])

    assert a == c
    assert a != b
    assert a != "not-an-attribute"
    assert hash(a) == hash(c)
    assert a.id() == "-1-3"
    assert b.is_above(a)
    assert a.is_below(b)
    assert not a.is_above(b)
    assert a.distance(b) == pytest.approx(1.0)
    assert a.improving_potential(b) == pytest.approx(1.0)
    assert b.improving_potential(a) == pytest.approx(0.0)
    assert a.max_distance_below(b) == pytest.approx(1.0)
    assert b.max_distance_below(a) == pytest.approx(0.0)
    assert a.is_closer(Attributes([1, 2]), b)
    assert a.eval_score() == pytest.approx(4.0)


def test_student_preference_blending():
    cfg = SimulationConfig(
        student_obs_noise=0.0,
        recommender=RecommenderConfig(trust=0.75),
    )
    rng = np.random.RandomState(0)

    s0 = School(cfg)
    s0.prestige = 4.0
    s1 = School(cfg)
    s1.prestige = 2.0

    st = Student(cfg)
    st.update_pref({0: 2.0, 1: 4.0}, [s0, s1], rng)
    assert st.pref[0] == pytest.approx(0.75 * 2.0 + 0.25 * 4.0, abs=1e-5)
    assert st.pref[1] == pytest.approx(0.75 * 4.0 + 0.25 * 2.0, abs=1e-5)


def test_school_decisions_pos_and_neg():
    cfg = SimulationConfig(
        num_attributes=1,
        attribute_scale=5,
        interaction=InteractionConfig(
            cost_factor=0.8,
            cheap_bound=1.0,
            attack_level=0.2,  # attack_amount = 1.0
            negative_utility=False,
            baseline_outcome="min",
        ),
    )
    school = School(cfg)
    school.attr = Attributes([5.0])

    # Cheap student (deficit 1 <= cheap_bound 1)
    cheap_st = Attributes([4.0])
    dec_cheap = school.decision(cheap_st)
    assert isinstance(dec_cheap, dict)
    assert dec_cheap["baseline"] == pytest.approx((4.0, 0.0))
    assert dec_cheap["truthful"] == pytest.approx((5.0, 0.8))
    assert dec_cheap["strategic"] == dec_cheap["truthful"]
    assert school.truthful_utility(cheap_st) == pytest.approx(4.2)

    # Expensive student (deficit 4 > cheap_bound 1)
    exp_st = Attributes([1.0])
    dec_exp = school.decision(exp_st)
    assert isinstance(dec_exp, dict)
    assert dec_exp["baseline"] == pytest.approx((1.0, 0.0))
    assert dec_exp["truthful"] == pytest.approx((5.0, 3.2))
    # Target is 5 - 1 = 4; improvement from 1 to 4 is 3; cost = 3 * 0.8 = 2.4
    assert dec_exp["strategic"] == pytest.approx((4.0, 2.4))

    # Negative utility adds offset = num_attributes * attribute_scale = 5
    cfg_neg = SimulationConfig(
        num_attributes=1,
        attribute_scale=5,
        interaction=InteractionConfig(
            cost_factor=0.8,
            cheap_bound=1.0,
            attack_level=0.2,
            negative_utility=True,
            baseline_outcome="average",
        ),
    )
    school_neg = School(cfg_neg)
    school_neg.attr = Attributes([5.0])
    dec_neg = school_neg.decision(exp_st)
    assert isinstance(dec_neg, dict)
    # baseline average of 1 and 5 is 3; offset is 5
    assert dec_neg["baseline"] == pytest.approx((3.0, 5.0))
    # truthful improves from 3 to 5 -> cost = 2 * 0.8 + 5 = 6.6
    assert dec_neg["truthful"] == pytest.approx((5.0, 6.6))


def test_school_generate_adaptive_cheap_bound():
    cfg = SimulationConfig(
        num_schools=4,
        school_capacity=5,
        num_students=20,
        num_years=3,
        interaction=InteractionConfig(cheap_bound=None),
    )
    rng = np.random.RandomState(123)
    school = School(cfg)
    school.generate(rng)
    assert school.size == 5
    assert school.cheap_bound is not None
    assert school.cheap_bound >= 0.0
    assert len(school.history) == cfg.recommender.history_years


def test_market_iterate_once_updates_state():
    cfg = SimulationConfig(
        num_schools=3,
        school_capacity=4,
        num_students=12,
        num_years=4,
        seed=7,
        recommender=RecommenderConfig(rec_size=3),
    )
    market = Market(cfg)
    market.generate()
    assert len(market.schools) == 3
    assert len(market.future_students) == 4
    assert market.known_density.sum() == pytest.approx(1.0)

    market.iterate_once(0)
    assert market.age == 1
    assert market.known_density.sum() == pytest.approx(1.0)
    total_students_matched = sum(
        sum(count for _, count in s.history[0].values()) for s in market.schools
    )
    assert total_students_matched == 12
