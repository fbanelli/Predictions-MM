"""Tests for Attributes, Student, School, and Market."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import SimulationConfig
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
    cfg = SimulationConfig(student_obs_noise=0.0, recommendation_weight=0.75)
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
        no_eval_attributes=1,
        scale_eval_attributes=5,
        alpha=0.8,
        cheap_bound=1.0,
        misbehaviour_pct=0.2,  # misbehaviour_amount = 1.0
        utility_composition="pos_min",
    )
    school = School(cfg)
    school.attr = Attributes([5.0])

    # Cheap student (deficit 1 <= cheap_bound 1)
    cheap_st = Attributes([4.0])
    dec_cheap = school.decision(cheap_st)
    assert isinstance(dec_cheap, dict)
    assert dec_cheap["standard"] == pytest.approx((4.0, 0.0))
    assert dec_cheap["best_for_student"] == pytest.approx((5.0, 0.8))
    assert dec_cheap["best_for_cheap"] == dec_cheap["best_for_student"]
    assert school.decision(cheap_st, return_utility_if_best=True) == pytest.approx(4.2)

    # Expensive student (deficit 4 > cheap_bound 1)
    exp_st = Attributes([1.0])
    dec_exp = school.decision(exp_st)
    assert isinstance(dec_exp, dict)
    assert dec_exp["standard"] == pytest.approx((1.0, 0.0))
    assert dec_exp["best_for_student"] == pytest.approx((5.0, 3.2))
    # Target is 5 - 1 = 4; improvement from 1 to 4 is 3; cost = 3 * 0.8 = 2.4
    assert dec_exp["best_for_cheap"] == pytest.approx((4.0, 2.4))

    # Negative utility adds offset = no_eval_attributes * scale_eval_attributes = 5
    cfg_neg = SimulationConfig(
        no_eval_attributes=1,
        scale_eval_attributes=5,
        alpha=0.8,
        cheap_bound=1.0,
        misbehaviour_pct=0.2,
        utility_composition="neg_average",
    )
    school_neg = School(cfg_neg)
    school_neg.attr = Attributes([5.0])
    dec_neg = school_neg.decision(exp_st)
    assert isinstance(dec_neg, dict)
    # standard average of 1 and 5 is 3; offset is 5
    assert dec_neg["standard"] == pytest.approx((3.0, 5.0))
    # best_for_student improves from 3 to 5 -> cost = 2 * 0.8 + 5 = 6.6
    assert dec_neg["best_for_student"] == pytest.approx((5.0, 6.6))


def test_school_generate_adaptive_cheap_bound():
    cfg = SimulationConfig(
        no_schools=4,
        school_capacity=5,
        no_students=20,
        no_years=3,
        cheap_bound=-1.0,
    )
    rng = np.random.RandomState(123)
    school = School(cfg)
    school.generate(rng)
    assert school.size == 5
    assert school.cheap_bound >= 0.0
    assert len(school.history) == cfg.no_years_rs


def test_market_iterate_once_updates_state():
    cfg = SimulationConfig(
        no_schools=3,
        school_capacity=4,
        no_students=12,
        no_years=4,
        rec_size=3,
        random_seed_no=7,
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
