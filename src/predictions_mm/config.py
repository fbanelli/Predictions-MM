"""Configuration dataclass and CSV I/O for market simulations."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .attributes import Attributes

ALL_STRATEGIES: tuple[str, ...] = ("standard", "best_for_student", "best_for_cheap")

# Mapping between CSV parameter names and dataclass field names where they differ
_CSV_TO_FIELD: dict[str, str] = {"misbehaviour_%": "misbehaviour_pct"}
_FIELD_TO_CSV: dict[str, str] = {v: k for k, v in _CSV_TO_FIELD.items()}

_INT_FIELDS: frozenset[str] = frozenset(
    {
        "no_eval_attributes",
        "scale_eval_attributes",
        "no_schools",
        "school_capacity",
        "no_years_rs",
        "no_known_schools",
        "no_students",
        "rec_size",
        "random_seed_no",
        "no_years",
        "k",
    }
)

_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "mu",
        "sigma",
        "student_obs_noise",
        "alpha",
        "misbehaviour_pct",
        "rs_obs_noise",
        "recommendation_weight",
        "cheap_bound",
    }
)


@dataclass
class SimulationConfig:
    """All parameters controlling a single school-choice market simulation."""

    no_eval_attributes: int = 1
    scale_eval_attributes: int = 5
    no_schools: int = 10
    mu: float = 1.0
    sigma: float = 3.0
    school_capacity: int = 20
    no_years_rs: int = 3
    eval_criteria: str = "sum"
    no_students: int = 200
    no_known_schools: int = 1
    student_obs_noise: float = 0.05
    k: int = 1
    recommendation_strategy: str = "KNN"
    rec_size: int = 10
    rs_obs_noise: float = 0.0005
    recommendation_weight: float = 1.0
    matching_algorithm: str = "DA-random"
    alpha: float = 0.95
    cheap_bound: float = -1.0
    misbehaviour_pct: float = 0.04
    market_structure: str = "all-best_for_student-one-best_for_cheap"
    school_attribute_values: str = "all_max"
    utility_composition: str = "pos_min"
    random_seed_no: int = 297
    no_years: int = 100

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

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SimulationConfig:
        """Build a SimulationConfig from a mapping (accepts CSV keys like ``misbehaviour_%``)."""
        valid_fields = {f.name for f in fields(cls) if f.init}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            field_name = _CSV_TO_FIELD.get(key.strip(), key.strip())
            if field_name not in valid_fields:
                continue
            if field_name in _INT_FIELDS:
                kwargs[field_name] = int(value)
            elif field_name in _FLOAT_FIELDS:
                kwargs[field_name] = float(value)
            else:
                kwargs[field_name] = str(value).strip()
        return cls(**kwargs)

    @classmethod
    def from_csv(cls, path: str | Path) -> SimulationConfig:
        """Load simulation parameters from a two-column (or annotated) CSV file."""
        raw: dict[str, Any] = {}
        with Path(path).open(mode="r", encoding="utf-8", newline="") as infile:
            reader = csv.reader(infile)
            for row in reader:
                if len(row) < 2:
                    continue
                key = row[0].strip()
                if not key or key.lower() == "variable name":
                    continue
                raw[key] = row[1].strip()
        return cls.from_dict(raw)

    def to_dict(self, *, csv_keys: bool = True) -> dict[str, Any]:
        """Serialize configurable parameters to a plain dictionary."""
        result: dict[str, Any] = {}
        for f in fields(self):
            if not f.init:
                continue
            key = _FIELD_TO_CSV.get(f.name, f.name) if csv_keys else f.name
            result[key] = getattr(self, f.name)
        return result

    def to_csv(self, path: str | Path) -> None:
        """Write configuration parameters to a CSV file readable by ``from_csv``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open(mode="w", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile)
            for key, value in self.to_dict(csv_keys=True).items():
                writer.writerow([key, value])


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
