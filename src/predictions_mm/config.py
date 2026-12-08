"""Three-stage configuration dataclasses aligned with the paper's architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .attributes import Attributes

SchoolStrategy = Literal["baseline", "truthful", "strategic"]
ALL_STRATEGIES: tuple[SchoolStrategy, ...] = ("baseline", "truthful", "strategic")

RecommenderStrategy = Literal["knn", "knn_plus", "default", "perfect_info", "default_old"]
MatchingMechanism = Literal["sd", "boston", "da", "boston_same_lottery"]
MatchingPriority = Literal["random", "by_result", "by_utility"]
BaselineOutcome = Literal["min", "average"]
SchoolAttributeInit = Literal["all_max", "random"]

_VALID_RECOMMENDER_STRATEGIES = frozenset(
    {"knn", "knn_plus", "default", "perfect_info", "default_old"}
)
_VALID_MECHANISMS = frozenset({"sd", "boston", "da", "boston_same_lottery"})
_VALID_PRIORITIES = frozenset({"random", "by_result", "by_utility"})
_VALID_BASELINES = frozenset({"min", "average"})
_VALID_SCHOOL_ATTRS = frozenset({"all_max", "random"})


@dataclass(frozen=True)
class RecommenderConfig:
    """Modeling stage: how past interaction outcomes inform student preferences."""

    strategy: RecommenderStrategy = "knn"
    history_years: int = 3
    k: int = 1
    rec_size: int = 10
    noise: float = 0.0005
    trust: float = 1.0

    def __post_init__(self) -> None:
        if self.strategy not in _VALID_RECOMMENDER_STRATEGIES:
            raise ValueError(f"Unknown recommender strategy: {self.strategy!r}")
        if self.history_years < 1:
            raise ValueError("history_years must be >= 1")
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if self.rec_size < 1:
            raise ValueError("rec_size must be >= 1")
        if self.noise < 0.0:
            raise ValueError("noise must be >= 0")
        if not (0.0 <= self.trust <= 1.0):
            raise ValueError("trust must be in [0, 1]")


@dataclass(frozen=True)
class MatchingConfig:
    """Matching stage: allocation mechanism and school priority ordering."""

    mechanism: MatchingMechanism = "da"
    priority: MatchingPriority = "random"

    def __post_init__(self) -> None:
        if self.mechanism not in _VALID_MECHANISMS:
            raise ValueError(f"Unknown matching mechanism: {self.mechanism!r}")
        if self.priority not in _VALID_PRIORITIES:
            raise ValueError(f"Unknown matching priority: {self.priority!r}")
        if self.mechanism == "sd" and self.priority == "by_utility":
            raise ValueError("Serial Dictatorship ('sd') does not support 'by_utility' priority")


@dataclass(frozen=True)
class InteractionConfig:
    """Interacting stage: school cost structure, utility offset, and adversarial attacks."""

    cost_factor: float = 0.95
    cost_exponent: float = 1.0
    negative_utility: bool = False
    baseline_outcome: BaselineOutcome = "min"
    cheap_bound: float | None = None
    attack_level: float = 0.04
    num_strategic_schools: int = 1
    school_attributes: SchoolAttributeInit = "all_max"

    def __post_init__(self) -> None:
        if self.cost_factor < 0.0:
            raise ValueError("cost_factor must be >= 0")
        if self.cost_exponent <= 0.0:
            raise ValueError("cost_exponent must be > 0")
        if self.baseline_outcome not in _VALID_BASELINES:
            raise ValueError(f"Unknown baseline_outcome: {self.baseline_outcome!r}")
        if self.cheap_bound is not None and self.cheap_bound < 0.0:
            raise ValueError("cheap_bound must be None (adaptive) or >= 0")
        if not (0.0 <= self.attack_level <= 1.0):
            raise ValueError("attack_level must be in [0, 1]")
        if self.num_strategic_schools < 0:
            raise ValueError("num_strategic_schools must be >= 0")
        if self.school_attributes not in _VALID_SCHOOL_ATTRS:
            raise ValueError(f"Unknown school_attributes: {self.school_attributes!r}")


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level market configuration composing Modeling, Matching, and Interacting stages."""

    num_schools: int = 10
    school_capacity: int = 20
    num_students: int = 200
    num_years: int = 100
    num_attributes: int = 1
    attribute_scale: int = 5
    student_mu: float = 1.0
    student_sigma: float = 3.0
    num_known_schools: int = 1
    student_obs_noise: float = 0.05
    seed: int = 297

    recommender: RecommenderConfig = field(default_factory=RecommenderConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)

    # Derived lookup tables populated in __post_init__
    all_attr_types: tuple[Attributes, ...] = field(init=False, repr=False, compare=False)
    max_eval_score: float = field(init=False, repr=False, compare=False)
    atts_by_distance: dict[Attributes, list[list[Attributes]]] = field(
        init=False, repr=False, compare=False
    )
    all_strategies: tuple[SchoolStrategy, ...] = field(
        default=ALL_STRATEGIES, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.num_attributes < 1:
            raise ValueError("num_attributes must be >= 1")
        if self.attribute_scale < 1:
            raise ValueError("attribute_scale must be >= 1")
        if self.num_schools < 1:
            raise ValueError("num_schools must be >= 1")
        if self.num_students < 1:
            raise ValueError("num_students must be >= 1")
        if self.school_capacity < 1:
            raise ValueError("school_capacity must be >= 1")
        if self.num_years < 1:
            raise ValueError("num_years must be >= 1")
        if not (1 <= self.num_known_schools <= self.num_schools):
            raise ValueError("num_known_schools must be in [1, num_schools]")
        if self.interaction.num_strategic_schools > self.num_schools:
            raise ValueError("num_strategic_schools cannot exceed num_schools")

        all_attrs = Attributes.all_combinations(self.num_attributes, self.attribute_scale)
        object.__setattr__(self, "all_attr_types", all_attrs)
        object.__setattr__(self, "max_eval_score", max(a.eval_score() for a in all_attrs))
        object.__setattr__(self, "atts_by_distance", _build_atts_by_distance(all_attrs))


def _build_atts_by_distance(
    all_attr_types: tuple[Attributes, ...],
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
