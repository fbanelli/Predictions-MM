"""Tests for SimulationConfig defaults, derived tables, and validation."""

import pytest

from predictions_mm.config import SimulationConfig


def test_default_config():
    cfg = SimulationConfig()
    assert cfg.no_eval_attributes == 1
    assert cfg.scale_eval_attributes == 5
    assert cfg.no_schools == 10
    assert cfg.school_capacity == 20
    assert cfg.no_students == 200
    assert cfg.matching_algorithm == "DA-random"
    assert cfg.misbehaviour_pct == pytest.approx(0.04)
    assert cfg.random_seed_no == 297
    assert cfg.no_years == 100
    assert cfg.max_eval_score == pytest.approx(5.0)
    assert len(cfg.all_attr_types) == 6
    assert cfg.utility_sign == "pos"
    assert cfg.standard_utility_mode == "min"


def test_multi_attribute_derived_fields():
    cfg = SimulationConfig(
        no_eval_attributes=2,
        scale_eval_attributes=3,
        utility_composition="neg_average",
    )
    assert len(cfg.all_attr_types) == 16
    assert cfg.max_eval_score == pytest.approx(6.0)
    assert cfg.utility_sign == "neg"
    assert cfg.standard_utility_mode == "average"


def test_atts_by_distance_ordering():
    cfg = SimulationConfig(no_eval_attributes=1, scale_eval_attributes=3)
    attr_0 = cfg.all_attr_types[0]
    groups = cfg.atts_by_distance[attr_0]
    assert [g[0].eval.tolist() for g in groups] == [[0.0], [1.0], [2.0], [3.0]]

    attr_1 = cfg.all_attr_types[1]
    groups_1 = cfg.atts_by_distance[attr_1]
    assert groups_1[0] == [attr_1]
    assert len(groups_1[1]) == 2  # distance 1: [0] and [2]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"no_eval_attributes": 0},
        {"scale_eval_attributes": 0},
        {"no_schools": 0},
        {"no_students": 0},
        {"school_capacity": 0},
        {"no_years": 0},
        {"no_years_rs": 0},
        {"recommendation_weight": -0.1},
        {"recommendation_weight": 1.1},
        {"eval_criteria": "product"},
        {"school_attribute_values": "invalid"},
        {"utility_composition": "zero_min"},
    ],
)
def test_config_validation_errors(kwargs):
    with pytest.raises(ValueError):
        SimulationConfig(**kwargs)
