"""Tests for matching mechanisms (SD, Boston, Deferred Acceptance, Boston_same_lottery)."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import MatchingConfig, SimulationConfig
from predictions_mm.matching import (
    boston_matching,
    boston_same_lottery,
    deferred_acceptance,
    run_matching,
    serial_dictatorship,
)
from predictions_mm.model import School, Student


def _make_schools(cfg: SimulationConfig, capacities: list[int]) -> list[School]:
    schools = []
    for cap in capacities:
        s = School(cfg)
        s.attr = Attributes([float(cfg.attribute_scale)])
        s.size = cap
        schools.append(s)
    return schools


def _make_students(
    cfg: SimulationConfig,
    scores: list[float],
    prefs: list[dict[int, float]],
) -> list[Student]:
    students = []
    for score, pref in zip(scores, prefs, strict=True):
        st = Student(cfg)
        st.attr = Attributes([score])
        st.pref = dict(pref)
        students.append(st)
    return students


def test_serial_dictatorship_by_result():
    cfg = SimulationConfig(num_schools=2, school_capacity=1, num_students=2)
    schools = _make_schools(cfg, [1, 1])
    # Student 1 has higher eval score, so should pick school 0 first
    students = _make_students(
        cfg,
        scores=[2.0, 5.0],
        prefs=[{0: 10.0, 1: 5.0}, {0: 10.0, 1: 5.0}],
    )
    alloc = serial_dictatorship(students, schools, "by_result", np.random.RandomState(0))
    assert alloc == {1: 0, 0: 1}


def test_deferred_acceptance_is_stable():
    cfg = SimulationConfig(num_schools=3, school_capacity=2, num_students=6)
    schools = _make_schools(cfg, [2, 2, 2])
    rng = np.random.RandomState(42)

    students = []
    for i in range(6):
        st = Student(cfg)
        st.attr = Attributes([float(i % 5)])
        st.pref = {j: float(rng.random()) for j in range(3)}
        students.append(st)

    alloc = deferred_acceptance(students, schools, "by_result", rng)
    assert len(alloc) == 6
    for s_id in range(3):
        assert sum(1 for assigned in alloc.values() if assigned == s_id) <= 2

    # Stability check under by_result priority
    for st_i, assigned_school in alloc.items():
        for s_id in range(3):
            if students[st_i].pref[s_id] > students[st_i].pref[assigned_school]:
                admitted = [k for k, v in alloc.items() if v == s_id]
                assert all(
                    students[k].attr.eval_score() >= students[st_i].attr.eval_score()
                    for k in admitted
                )


def test_boston_handles_exhausted_preferences():
    cfg = SimulationConfig(num_schools=2, school_capacity=1, num_students=3)
    schools = _make_schools(cfg, [1, 1])
    students = _make_students(
        cfg,
        scores=[1.0, 5.0, 3.0],
        prefs=[{0: 1.0}, {0: 1.0}, {0: 1.0}],
    )
    alloc = boston_matching(students, schools, "by_result", np.random.RandomState(0))
    assert alloc == {1: 0}


@pytest.mark.parametrize(
    "matching",
    [
        MatchingConfig("sd", "random"),
        MatchingConfig("sd", "by_result"),
        MatchingConfig("boston", "random"),
        MatchingConfig("boston", "by_result"),
        MatchingConfig("boston", "by_utility"),
        MatchingConfig("da", "random"),
        MatchingConfig("da", "by_result"),
        MatchingConfig("da", "by_utility"),
        MatchingConfig("boston_same_lottery", "random"),
    ],
)
def test_all_matching_mechanisms_respect_capacity(matching: MatchingConfig):
    cfg = SimulationConfig(num_schools=3, school_capacity=2, num_students=8)
    schools = _make_schools(cfg, [2, 2, 2])
    rng = np.random.RandomState(11)
    students = _make_students(
        cfg,
        scores=[float(i % 6) for i in range(8)],
        prefs=[{0: rng.random(), 1: rng.random(), 2: rng.random()} for _ in range(8)],
    )
    alloc = run_matching(students, schools, matching, rng)
    for s_id in range(3):
        assigned = sum(1 for v in alloc.values() if v == s_id)
        assert assigned == 2


def test_boston_same_lottery_assigns_up_to_capacity():
    cfg = SimulationConfig(num_schools=2, school_capacity=1, num_students=3)
    schools = _make_schools(cfg, [1, 1])
    students = _make_students(
        cfg,
        scores=[1.0, 2.0, 3.0],
        prefs=[{0: 2.0, 1: 1.0}, {0: 2.0, 1: 1.0}, {0: 2.0, 1: 1.0}],
    )
    alloc = boston_same_lottery(students, schools, np.random.RandomState(5))
    assert len(alloc) == 2
    assert set(alloc.values()) == {0, 1}
