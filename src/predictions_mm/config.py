"""Configuration dataclass for market simulations."""

from __future__ import annotations

from dataclasses import dataclass, field

from .attributes import Attributes

ALL_STRATEGIES: tuple[str, ...] = ("standard", "best_for_student", "best_for_cheap")


@dataclass
class SimulationConfig:
    """All parameters controlling a single school-choice market simulation."""

    # Evaluation attributes (e.g. math score, English score)
    no_eval_attributes: int = 1
    scale_eval_attributes: int = 5  # ratings in [0, scale_eval_attributes]
    eval_criteria: str = "sum"  # how evaluation criteria aggregate into a score

    # Student attribute distribution (normal, rounded & clipped to scale)
    mu: float = 1.0
    sigma: float = 3.0

    # Market size & capacity
    no_schools: int = 10
    school_capacity: int = 20
    no_students: int = 200
    no_years: int = 100

    # Initial student awareness & observation noise
    no_known_schools: int = 1
    student_obs_noise: float = 0.05

    # Recommender system settings
    no_years_rs: int = 3
    k: int = 1  # neighbours for KNN / KNN+
    recommendation_strategy: str = "KNN"  # KNN, KNN+, default, perfect_info, default_old
    rec_size: int = 10
    rs_obs_noise: float = 0.0005
    recommendation_weight: float = 1.0  # weight in [0, 1] placed on RS vs direct observation

    # Matching mechanism: <SD|Boston|DA>-<random|by_result|by_utility> or Boston_same_lottery
    matching_algorithm: str = "DA-random"

    # School utility & strategic behaviour
    alpha: float = 0.95  # fraction of extra student improvement incurred as school cost
    cheap_bound: float = -1.0  # -1 = adaptive from student distribution; >= 0 = fixed threshold
    misbehaviour_pct: float = 0.04  # fraction of max score withheld from expensive students
    market_structure: str = "all-best_for_student-one-best_for_cheap"
    school_attribute_values: str = "all_max"  # all_max or random
    utility_composition: str = "pos_min"  # pos_min, pos_average, neg_min, neg_average

    # Reproducibility
    random_seed_no: int = 297

    # Derived lookup tables populated in __post_init__
    all_attr_types: list[Attributes] = field(init=False, repr=False, compare=False)
    max_eval_score: float = field(init=False, repr=False, compare=False)
    atts_by_distance: dict[Attributes, list[list[Attributes]]] = field(
        init=False, repr=False, compare=False
    )
    all_strategies: tuple[str, ...] = field(
        default=ALL_STRATEGIES, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.no_eval_attributes < 1:
            raise ValueError("no_eval_attributes must be >= 1")
        if self.scale_eval_attributes < 1:
            raise ValueError("scale_eval_attributes must be >= 1")
        if self.no_schools < 1:
            raise ValueError("no_schools must be >= 1")
        if self.no_students < 1:
            raise ValueError("no_students must be >= 1")
        if self.school_capacity < 1:
            raise ValueError("school_capacity must be >= 1")
        if self.no_years < 1:
            raise ValueError("no_years must be >= 1")
        if self.no_years_rs < 1:
            raise ValueError("no_years_rs must be >= 1")
        if not (0.0 <= self.recommendation_weight <= 1.0):
            raise ValueError("recommendation_weight must be in [0, 1]")
        if self.eval_criteria != "sum":
            raise ValueError(f"Unsupported eval_criteria: {self.eval_criteria!r}")
        if self.school_attribute_values not in {"all_max", "random"}:
            raise ValueError(
                f"Unsupported school_attribute_values: {self.school_attribute_values!r}"
            )
        if self.utility_composition not in {"pos_min", "pos_average", "neg_min", "neg_average"}:
            raise ValueError(f"Unsupported utility_composition: {self.utility_composition!r}")

        self.all_attr_types = Attributes.all_combinations(
            self.no_eval_attributes,
            self.scale_eval_attributes,
            eval_criteria=self.eval_criteria,
        )
        self.max_eval_score = max(a.eval_score() for a in self.all_attr_types)
        self.atts_by_distance = _build_atts_by_distance(self.all_attr_types)

    @property
    def utility_sign(self) -> str:
        """'pos' or 'neg'."""
        return self.utility_composition[:3]

    @property
    def standard_utility_mode(self) -> str:
        """'min' or 'average'."""
        return self.utility_composition[4:]


def _build_atts_by_distance(
    all_attr_types: list[Attributes],
) -> dict[Attributes, list[list[Attributes]]]:
    """For each attribute type, group all attribute types by ascending Euclidean distance."""
    result: dict[Attributes, list[list[Attributes]]] = {}
    for attr in all_attr_types:
        by_dist: dict[float, list[Attributes]] = {}
        for other in all_attr_types:
            d = attr.distance(other)
            by_dist.setdefault(d, []).append(other)
        result[attr] = [by_dist[d] for d in sorted(by_dist)]
    return result
