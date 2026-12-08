"""Tests for three-stage SimulationConfig dataclasses, derived tables, and validation."""

import pytest

from predictions_mm.config import (
    InteractionConfig,
    MatchingConfig,
    RecommenderConfig,
    SimulationConfig,
)


def test_default_config():
    cfg = SimulationConfig()
    assert cfg.num_attributes == 1
    assert cfg.attribute_scale == 5
    assert cfg.num_schools == 10
    assert cfg.school_capacity == 20
    assert cfg.num_students == 200
    assert cfg.num_years == 100
    assert cfg.seed == 297
    assert cfg.max_eval_score == pytest.approx(5.0)
    assert len(cfg.all_attr_types) == 6

    assert cfg.recommender == RecommenderConfig()
    assert cfg.matching == MatchingConfig(mechanism="da", priority="random")
    assert cfg.interaction == InteractionConfig(
        cost_factor=0.95,
        negative_utility=False,
        baseline_outcome="min",
        cheap_bound=None,
        attack_level=0.04,
        num_strategic_schools=1,
        school_attributes="all_max",
    )


def test_multi_attribute_derived_fields():
    cfg = SimulationConfig(
        num_attributes=2,
        attribute_scale=3,
        interaction=InteractionConfig(negative_utility=True, baseline_outcome="average"),
    )
    assert len(cfg.all_attr_types) == 16
    assert cfg.max_eval_score == pytest.approx(6.0)
    assert cfg.interaction.negative_utility is True
    assert cfg.interaction.baseline_outcome == "average"


def test_atts_by_distance_ordering():
    cfg = SimulationConfig(num_attributes=1, attribute_scale=3)
    attr_0 = cfg.all_attr_types[0]
    groups = cfg.atts_by_distance[attr_0]
    assert [g[0].eval.tolist() for g in groups] == [[0.0], [1.0], [2.0], [3.0]]

    attr_1 = cfg.all_attr_types[1]
    groups_1 = cfg.atts_by_distance[attr_1]
    assert groups_1[0] == [attr_1]
    assert len(groups_1[1]) == 2  # distance 1: [0] and [2]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SimulationConfig(num_attributes=0),
        lambda: SimulationConfig(attribute_scale=0),
        lambda: SimulationConfig(num_schools=0),
        lambda: SimulationConfig(num_students=0),
        lambda: SimulationConfig(school_capacity=0),
        lambda: SimulationConfig(num_years=0),
        lambda: SimulationConfig(num_schools=2, num_known_schools=3),
        lambda: SimulationConfig(
            num_schools=2, interaction=InteractionConfig(num_strategic_schools=3)
        ),
        lambda: RecommenderConfig(strategy="unknown"),  # type: ignore[arg-type]
        lambda: RecommenderConfig(history_years=0),
        lambda: RecommenderConfig(k=0),
        lambda: RecommenderConfig(rec_size=0),
        lambda: RecommenderConfig(noise=-0.1),
        lambda: RecommenderConfig(trust=-0.1),
        lambda: RecommenderConfig(trust=1.1),
        lambda: MatchingConfig(mechanism="unknown"),  # type: ignore[arg-type]
        lambda: MatchingConfig(priority="unknown"),  # type: ignore[arg-type]
        lambda: MatchingConfig(mechanism="sd", priority="by_utility"),
        lambda: InteractionConfig(cost_factor=-0.1),
        lambda: InteractionConfig(cost_exponent=0.0),
        lambda: InteractionConfig(cost_exponent=-1.0),
        lambda: InteractionConfig(baseline_outcome="invalid"),  # type: ignore[arg-type]
        lambda: InteractionConfig(cheap_bound=-1.0),
        lambda: InteractionConfig(attack_level=1.5),
        lambda: InteractionConfig(num_strategic_schools=-1),
        lambda: InteractionConfig(school_attributes="invalid"),  # type: ignore[arg-type]
    ],
)
def test_config_validation_errors(factory):
    with pytest.raises(ValueError):
        factory()
