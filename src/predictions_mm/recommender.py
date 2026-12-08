"""Recommender system strategies predicting expected student graduation outcomes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .attributes import Attributes
    from .config import SimulationConfig
    from .model import School
    from .policy import HistorySnapshot


def _predict_default(
    st_attr: Attributes,
    school: School,
    config: SimulationConfig,
    year_no: int,
) -> float:
    """Closest student in school history (breaking ties in favor of more recent years)."""
    oldest_year = year_no + 1
    history_years = config.recommender.history_years
    closest_attr: Attributes | None = None
    closest_eval: float = -1.0

    for i in range(history_years):
        year = (i + oldest_year) % history_years
        for attr, (val, _count) in school.history[year].items():
            if closest_attr is None or attr.is_closer(st_attr, closest_attr):
                closest_attr = attr
                closest_eval = float(val)

    if closest_attr is None:
        return (school.prestige + st_attr.eval_score()) / 2.0

    if closest_attr.eval_score() > st_attr.eval_score():
        closest_eval -= config.recommender.noise
    return closest_eval


def _predict_perfect_info(
    st_attr: Attributes,
    school: School,
    year_no: int,
    public_history: HistorySnapshot,
) -> float:
    """Oracle prediction using the school's actual active policy."""
    outcome, _cost = school.policy_outcome(st_attr, year_no=year_no, public_history=public_history)
    return float(outcome)


def _predict_knn(
    st_attr: Attributes,
    school: School,
    config: SimulationConfig,
    rng: np.random.RandomState,
    *,
    optimised: bool,
) -> float:
    """K-nearest-neighbours average outcome from the school's recent history."""
    rec = config.recommender
    k = rec.k
    ordered_atts = config.atts_by_distance[st_attr]
    history_years = rec.history_years

    num_nbhs = 0
    average = 0.0
    for dist_group in ordered_atts:
        if num_nbhs >= k:
            break
        current_nbhs_outcome: list[float] = []
        for attr_other in dist_group:
            for year in range(history_years):
                if attr_other in school.history[year]:
                    val, num_students = school.history[year][attr_other]
                    outcome = float(val)
                    if optimised and attr_other.eval_score() > st_attr.eval_score():
                        outcome -= rec.noise
                    current_nbhs_outcome.extend([outcome] * int(num_students))

        current_no = len(current_nbhs_outcome)
        if current_no > 0:
            remaining = k - num_nbhs
            if current_no <= remaining:
                average = (average * num_nbhs + sum(current_nbhs_outcome)) / (num_nbhs + current_no)
                num_nbhs += current_no
            else:
                chosen = rng.choice(current_nbhs_outcome, remaining)
                average = (average * num_nbhs + float(np.sum(chosen))) / k
                num_nbhs = k

    return average


def _predict_default_old(
    st_attr: Attributes,
    school: School,
    config: SimulationConfig,
) -> float:
    """Legacy history-matching recommender with below/above interpolation fallback."""
    outcome = 0.0
    num_years_records = 0
    history_years = config.recommender.history_years

    for i in range(history_years):
        if st_attr in school.history[i]:
            outcome += float(school.history[i][st_attr][0])
            num_years_records += 1

    if num_years_records > 0:
        return outcome / num_years_records

    closest_below: Attributes | None = None
    closest_above: Attributes | None = None
    below_outcome: float = -1.0
    above_outcome: float = -1.0
    max_outcome: float = -1.0

    for i in range(history_years):
        for attr, (val, _count) in school.history[i].items():
            fval = float(val)
            if st_attr.is_above(attr):
                if closest_below is None or attr.is_closer(st_attr, closest_below):
                    closest_below = attr
                    below_outcome = fval
            elif st_attr.is_below(attr):
                if closest_above is None or attr.is_closer(st_attr, closest_above):
                    closest_above = attr
                    above_outcome = fval
            if fval > max_outcome:
                max_outcome = fval

    if below_outcome != -1.0:
        if above_outcome == -1.0:
            above_outcome = max_outcome
        return (below_outcome + above_outcome) / 2.0

    return (school.prestige + st_attr.eval_score()) / 2.0


def predict_school_outcome(
    st_attr: Attributes,
    school: School,
    config: SimulationConfig,
    year_no: int,
    rng: np.random.RandomState,
    public_history: HistorySnapshot = (),
) -> float:
    """Predict expected graduation outcome for ``st_attr`` at ``school``."""
    rs = config.recommender.strategy
    if rs == "default":
        return _predict_default(st_attr, school, config, year_no)
    if rs == "perfect_info":
        return _predict_perfect_info(st_attr, school, year_no, public_history)
    if rs == "knn":
        return _predict_knn(st_attr, school, config, rng, optimised=False)
    if rs == "knn_plus":
        return _predict_knn(st_attr, school, config, rng, optimised=True)
    if rs == "default_old":
        return _predict_default_old(st_attr, school, config)
    raise ValueError(f"Unknown recommender strategy: {rs!r}")


def recommend_for_student(
    st_attr: Attributes,
    st_pref: dict[int, float],
    schools: list[School],
    config: SimulationConfig,
    year_no: int,
    rng: np.random.RandomState,
    public_history: HistorySnapshot | None = None,
) -> dict[int, float]:
    """Return noisy predicted outcomes for the top ``rec_size`` plus already-known schools."""
    noise = config.recommender.noise
    hist: HistorySnapshot = () if public_history is None else public_history

    def add_noise(x: float) -> float:
        score = x + (rng.random() * 2.0 - 1.0) * noise
        epsilon = rng.random() * min(noise / 10.0, 1e-6)
        return float(min(max(score, 0.0), config.max_eval_score) + epsilon)

    predicted = np.array(
        [
            add_noise(predict_school_outcome(st_attr, s, config, year_no, rng, hist))
            for s in schools
        ],
        dtype=float,
    )

    rec_size = config.recommender.rec_size
    if rec_size < len(schools):
        recommended_indices = [int(i) for i in np.argpartition(-predicted, rec_size)[:rec_size]]
    else:
        recommended_indices = list(range(len(schools)))

    recommended_indices.extend(st_pref.keys())
    return {s_idx: float(predicted[s_idx]) for s_idx in recommended_indices}
