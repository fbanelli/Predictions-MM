"""Evaluation attributes for students and schools."""

from __future__ import annotations

from itertools import product

import numpy as np


class Attributes:
    """Discrete evaluation attributes for a student or school."""

    def __init__(self, eval_values: np.ndarray | list[float] | tuple[float, ...]) -> None:
        arr = np.array(eval_values, dtype=float, copy=True)
        arr.flags.writeable = False
        self.eval: np.ndarray = arr

    def __repr__(self) -> str:
        return f"Attributes({self.eval.tolist()!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Attributes):
            return False
        return bool(np.array_equal(self.eval, other.eval))

    def __hash__(self) -> int:
        return hash(tuple(self.eval.tolist()))

    def id(self) -> str:
        """String identifier used in statistics and dataframe column names (e.g. '-0', '-3-5')."""
        return "".join(f"-{int(v)}" for v in self.eval)

    def is_above(self, other: Attributes) -> bool:
        """Return True if all entries are >= the corresponding entries in ``other``."""
        return bool((self.eval >= other.eval).all())

    def is_below(self, other: Attributes) -> bool:
        """Return True if all entries are <= the corresponding entries in ``other``."""
        return bool((self.eval <= other.eval).all())

    def is_closer(self, to_attr: Attributes, other_attr: Attributes) -> bool:
        """Return True if ``self`` is at least as close in L1 distance to ``to_attr``."""
        distance_to_self = float(np.abs(to_attr.eval - self.eval).sum())
        distance_to_other = float(np.abs(to_attr.eval - other_attr.eval).sum())
        return distance_to_self <= distance_to_other

    def max_distance_below(self, other_attr: Attributes) -> float:
        """Return how far below ``other_attr`` this attribute vector goes on its worst criterion."""
        return float(-min(float(np.min(self.eval - other_attr.eval)), 0.0))

    def distance(self, other_attr: Attributes) -> float:
        """Euclidean distance between two attribute vectors."""
        return float(np.linalg.norm(self.eval - other_attr.eval))

    def improving_potential(self, school_attr: Attributes) -> float:
        """Total deficit below ``school_attr`` across all evaluation criteria."""
        return float(np.maximum(school_attr.eval - self.eval, 0.0).sum())

    def eval_score(self) -> float:
        """Aggregate evaluation criteria into a scalar score (sum)."""
        return float(np.sum(self.eval))

    @classmethod
    def zeros(cls, num_attributes: int) -> Attributes:
        return cls(np.zeros(num_attributes, dtype=float))

    @classmethod
    def sample(
        cls,
        num_attributes: int,
        attribute_scale: int,
        mu: float,
        sigma: float,
        rng: np.random.RandomState,
    ) -> Attributes:
        """Sample normally distributed attributes, rounded and clipped to ``[0, scale]``."""
        raw = rng.normal(mu, sigma, num_attributes)
        ratings = np.array(
            [min(max(round(float(x)), 0), attribute_scale) for x in raw],
            dtype=float,
        )
        return cls(ratings)

    @classmethod
    def all_combinations(cls, num_attributes: int, attribute_scale: int) -> tuple[Attributes, ...]:
        """Return all possible discrete attribute combinations in lexicographic order."""
        return tuple(
            cls(np.array(vals, dtype=float))
            for vals in product(range(attribute_scale + 1), repeat=num_attributes)
        )
