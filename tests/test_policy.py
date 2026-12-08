"""Tests for pluggable SchoolPolicy, outcome clipping, public_history, and cost_exponent."""

import pytest

from predictions_mm.attributes import Attributes
from predictions_mm.config import InteractionConfig, RecommenderConfig, SimulationConfig
from predictions_mm.model import School
from predictions_mm.policy import (
    BaselinePolicy,
    BasePolicy,
    SchoolObservation,
    SchoolPolicy,
    ThresholdAttackPolicy,
    TruthfulPolicy,
)
from predictions_mm.simulation import Simulation


def test_builtin_policies_satisfy_protocol():
    for policy in (BaselinePolicy(), TruthfulPolicy(), ThresholdAttackPolicy(0.1)):
        assert isinstance(policy, SchoolPolicy)


def test_quadratic_cost_exponent():
    cfg = SimulationConfig(
        num_attributes=1,
        attribute_scale=5,
        interaction=InteractionConfig(
            cost_factor=0.5,
            cost_exponent=2.0,
            negative_utility=False,
            baseline_outcome="min",
        ),
    )
    school = School(cfg)
    school.attr = Attributes([5.0])

    # Student at 2.0 -> improvement of 3.0 -> quadratic cost = 0.5 * (3^2) = 4.5
    val, cost = school.evaluate_outcome(Attributes([2.0]), 5.0)
    assert val == pytest.approx(5.0)
    assert cost == pytest.approx(4.5)


def test_outcome_clipping_enforces_legal_bounds():
    cfg = SimulationConfig(
        num_attributes=1,
        attribute_scale=5,
        interaction=InteractionConfig(cost_factor=0.5, baseline_outcome="min"),
    )
    school = School(cfg)
    school.attr = Attributes([5.0])
    st = Attributes([3.0])

    # Trying to push below baseline (3.0) gets clipped to 3.0 with 0 cost
    val_low, cost_low = school.evaluate_outcome(st, -10.0)
    assert val_low == pytest.approx(3.0)
    assert cost_low == pytest.approx(0.0)

    # Trying to push above school_attr (5.0) gets clipped to 5.0
    val_high, cost_high = school.evaluate_outcome(st, 999.0)
    assert val_high == pytest.approx(5.0)
    assert cost_high == pytest.approx(1.0)


def test_custom_policy_with_public_history_and_read_only_guard():
    seen_history_lengths: list[int] = []
    mutation_blocked = False

    class UndercuttingPolicy(BasePolicy):
        name = "undercut"

        def decide(self, obs: SchoolObservation) -> float:
            nonlocal mutation_blocked
            seen_history_lengths.append(len(obs.public_history))
            assert len(obs.public_history) == obs.market.num_schools
            # Verify public_history is read-only
            if obs.public_history and obs.public_history[0]:
                with pytest.raises(TypeError):
                    obs.public_history[0][0] = {}  # type: ignore[index]
                mutation_blocked = True
            return float(obs.baseline_attributes.eval_score())

    cfg = SimulationConfig(
        num_schools=2,
        school_capacity=4,
        num_students=8,
        num_years=3,
        seed=13,
        recommender=RecommenderConfig(history_years=2, rec_size=2, k=1),
    )
    res = Simulation(cfg).simulate(policies=[TruthfulPolicy(), UndercuttingPolicy()])

    assert res.schools["strategy"].tolist() == ["truthful", "undercut"]
    assert seen_history_lengths
    assert mutation_blocked
    school1 = res.yearly[res.yearly["school_id"] == 1]
    assert (school1["utility"] == school1["utility_baseline"]).all()
