"""Pluggable school policy interface and built-in policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import scipy.stats as stats

from .attributes import Attributes
from .config import BaselineOutcome

HistorySnapshot = tuple[Mapping[int, Mapping[Attributes, tuple[float, int]]], ...]


@dataclass(frozen=True)
class MarketInfo:
    """Static market parameters known to a school."""

    school_id: int
    num_schools: int
    school_capacity: int
    num_students: int
    num_years: int
    school_attributes: np.ndarray
    attribute_scale: int
    student_mu: float
    student_sigma: float
    cost_factor: float
    cost_exponent: float
    negative_utility: bool
    baseline_outcome: BaselineOutcome
    history_years: int

    @property
    def max_eval_score(self) -> float:
        return float(len(self.school_attributes) * self.attribute_scale)


@dataclass(frozen=True)
class SchoolObservation:
    """Observation passed to a school policy when deciding an outcome for a student type."""

    year: int
    student_attributes: Attributes
    baseline_attributes: Attributes
    cohort_size: int
    public_history: HistorySnapshot
    market: MarketInfo


@runtime_checkable
class SchoolPolicy(Protocol):
    """Protocol for pluggable school interaction policies."""

    name: str

    def reset(self, market: MarketInfo) -> None:
        """Called once before year 0 with static market info."""
        ...

    def decide(self, obs: SchoolObservation) -> float | np.ndarray:
        """Return target graduation attribute(s) for ``obs.student_attributes``.

        The simulator clips the returned target to ``[baseline_attributes, school_attributes]``
        and computes the resulting effort cost and utility.
        """
        ...


class BasePolicy(ABC):
    """Convenience base class with a default no-op ``reset`` method."""

    name: str = "custom"

    def reset(self, market: MarketInfo) -> None:  # noqa: B027
        """Override to precompute thresholds or initialize episode state."""

    @abstractmethod
    def decide(self, obs: SchoolObservation) -> float | np.ndarray:
        """Return target graduation attribute(s) for ``obs.student_attributes``."""


class BaselinePolicy(BasePolicy):
    """Zero extra effort: leaves every student at their baseline outcome."""

    name: str = "baseline"

    def decide(self, obs: SchoolObservation) -> np.ndarray:
        return obs.baseline_attributes.eval


class TruthfulPolicy(BasePolicy):
    """One-step optimal truthful interaction: raises every student to the school's level."""

    name: str = "truthful"

    def decide(self, obs: SchoolObservation) -> np.ndarray:
        return obs.market.school_attributes


class ThresholdAttackPolicy(BasePolicy):
    """Paper's adversarial interaction attack parameterized by ``attack_level`` in ``[0, 1]``.

    Students whose improving potential is at most ``cheap_bound`` are treated truthfully;
    more expensive students are capped at ``school_attributes - attack_level * max_eval_score``.
    When ``cheap_bound`` is ``None``, it is computed adaptively from the student distribution.
    """

    name: str = "strategic"

    def __init__(
        self,
        attack_level: float = 0.04,
        cheap_bound: float | None = None,
    ) -> None:
        if not (0.0 <= attack_level <= 1.0):
            raise ValueError("attack_level must be in [0, 1]")
        if cheap_bound is not None and cheap_bound < 0.0:
            raise ValueError("cheap_bound must be None or >= 0")
        self.attack_level = attack_level
        self.cheap_bound = cheap_bound
        self._resolved_bound: float = 0.0 if cheap_bound is None else cheap_bound

    def reset(self, market: MarketInfo) -> None:
        if self.cheap_bound is not None:
            self._resolved_bound = self.cheap_bound
        else:
            self._resolved_bound = compute_adaptive_cheap_bound(market)

    def decide(self, obs: SchoolObservation) -> np.ndarray:
        school_attr = Attributes(obs.market.school_attributes)
        if obs.student_attributes.improving_potential(school_attr) <= self._resolved_bound:
            return obs.market.school_attributes
        attack_amount = self.attack_level * obs.market.max_eval_score
        return obs.market.school_attributes - attack_amount


def compute_adaptive_cheap_bound(market: MarketInfo) -> float:
    """Compute the improving-potential threshold separating cheap from expensive students."""
    mu = market.student_mu
    sigma = market.student_sigma
    max_rating = market.attribute_scale
    school_attr = Attributes(market.school_attributes)
    all_attrs = Attributes.all_combinations(len(market.school_attributes), max_rating)

    attr_pr_dist: dict[Attributes, tuple[float, int]] = {}
    max_dist = 0
    for attr in all_attrs:
        pr = 1.0
        for e in attr.eval:
            if e == 0:
                pr *= float(stats.norm.cdf(0.5, mu, sigma))
            elif e == max_rating:
                pr *= float(1.0 - stats.norm.cdf(e - 0.5, mu, sigma))
            else:
                pr *= float(
                    stats.norm.cdf(e + 0.5, mu, sigma) - stats.norm.cdf(e - 0.5, mu, sigma)
                )
        d = int(attr.improving_potential(school_attr))
        max_dist = max(max_dist, d)
        attr_pr_dist[attr] = (pr, d)

    dist_pr = {
        d: sum(pr for pr, dist in attr_pr_dist.values() if dist == d)
        for d in range(max_dist + 1)
    }

    if not market.negative_utility:
        wanted = float(min(market.school_capacity, market.num_students))
    else:
        wanted = float(
            max(0, market.num_students - (market.num_schools - 1) * market.school_capacity)
        )
        wanted = min(wanted, float(market.school_capacity))
    wanted *= market.num_schools / (2.0 * market.num_students)

    cheap_bound = 0.0
    pr_so_far = 0.0
    for d in range(max_dist + 1):
        if pr_so_far < wanted:
            pr_so_far += dist_pr[d]
            cheap_bound = float(d)
        else:
            break
    return cheap_bound
