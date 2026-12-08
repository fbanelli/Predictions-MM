"""Tests for matching mechanisms (SD, Boston, Deferred Acceptance, Boston_same_lottery)."""

import numpy as np
import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import SimulationConfig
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
        s.attr = Attributes([float(cfg.scale_eval_attributes)])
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
    cfg = SimulationConfig(no_schools=2, school_capacity=1, no_students=2)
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
    cfg = SimulationConfig(no_schools=3, school_capacity=2, no_students=6)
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
    # Capacity respected
    for s_id in range(3):
        assert sum(1 for assigned in alloc.values() if assigned == s_id) <= 2

    # Stability check under by_result priority: no student prefers a school that
    # admitted a strictly lower-scoring student.
    for st_i, assigned_school in alloc.items():
        for s_id in range(3):
            if students[st_i].pref[s_id] > students[st_i].pref[assigned_school]:
                admitted = [k for k, v in alloc.items() if v == s_id]
                assert all(
                    students[k].attr.eval_score() >= students[st_i].attr.eval_score()
                    for k in admitted
                )


def test_boston_handles_exhausted_preferences():
    cfg = SimulationConfig(no_schools=2, school_capacity=1, no_students=3)
    schools = _make_schools(cfg, [1, 1])
    # All 3 students only list school 0 -> only 1 can be assigned, 2 remain unassigned
    students = _make_students(
        cfg,
        scores=[1.0, 5.0, 3.0],
        prefs=[{0: 1.0}, {0: 1.0}, {0: 1.0}],
    )
    alloc = boston_matching(students, schools, "by_result", np.random.RandomState(0))
    assert alloc == {1: 0}


@pytest.mark.parametrize(
    "algorithm",
    [
        "SD-random",
        "SD-by_result",
        "Boston-random",
        "Boston-by_result",
        "Boston-by_utility",
        "DA-random",
        "DA-by_result",
        "DA-by_utility",
        "Boston_same_lottery",
    ],
)
def test_all_matching_mechanisms_respect_capacity(algorithm: str):
    cfg = SimulationConfig(no_schools=3, school_capacity=2, no_students=8)
    schools = _make_schools(cfg, [2, 2, 2])
    rng = np.random.RandomState(11)
    students = _make_students(
        cfg,
        scores=[float(i % 6) for i in range(8)],
        prefs=[{0: rng.random(), 1: rng.random(), 2: rng.random()} for _ in range(8)],
    )
    alloc = run_matching(students, schools, algorithm, rng)
    for s_id in range(3):
        assigned = sum(1 for v in alloc.values() if v == s_id)
        assert assigned == 2


def test_boston_same_lottery_assigns_up_to_capacity():
    cfg = SimulationConfig(no_schools=2, school_capacity=1, no_students=3)
    schools = _make_schools(cfg, [1, 1])
    students = _make_students(
        cfg,
        scores=[1.0, 2.0, 3.0],
        prefs=[{0: 2.0, 1: 1.0}, {0: 2.0, 1: 1.0}, {0: 2.0, 1: 1.0}],
    )
    alloc = boston_same_lottery(students, schools, np.random.RandomState(5))
    assert len(alloc) == 2
    assert set(alloc.values()) == {0, 1}


def test_invalid_matching_algorithm_raises():
    cfg = SimulationConfig(no_schools=1, school_capacity=1, no_students=1)
    schools = _make_schools(cfg, [1])
    students = _make_students(cfg, [1.0], [{0: 1.0}])
    with pytest.raises(ValueError):
        run_matching(students, schools, "UNKNOWN-random", np.random.RandomState(0))
    with pytest.raises(ValueError):
        run_matching(students, schools, "DA-unknown", np.random.RandomState(0))
