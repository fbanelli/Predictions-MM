"""Two-sided school choice matching mechanisms (SD, Boston, Deferred Acceptance)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import MatchingConfig, MatchingPriority
    from .model import School, Student


def _school_priority_orders(
    students: list[Student],
    schools: list[School],
    priority: MatchingPriority,
    rng: np.random.RandomState,
) -> dict[int, dict[int, int]]:
    """Build per-school student rank maps ``{school_id: {student_id: rank}}`` (0 = highest)."""
    num_students = len(students)
    student_indices = list(range(num_students))
    school_ids = range(len(schools))

    if priority == "random":
        order = {s_id: rng.permutation(student_indices) for s_id in school_ids}
    elif priority == "by_result":
        scored = [(i, students[i].attr.eval_score()) for i in student_indices]
        univ_order = [pair[0] for pair in sorted(scored, key=lambda x: -x[1])]
        order = {s_id: univ_order for s_id in school_ids}
    elif priority == "by_utility":
        order = {}
        for s_id in school_ids:
            scored = [
                (i, schools[s_id].truthful_utility(students[i].attr))
                for i in range(num_students)
            ]
            order[s_id] = [pair[0] for pair in sorted(scored, key=lambda x: -x[1])]
    else:
        raise ValueError(f"Unknown matching priority: {priority!r}")

    return {
        s_id: {int(order[s_id][rank]): rank for rank in range(num_students)}
        for s_id in school_ids
    }


def _student_preference_lists(students: list[Student]) -> dict[int, list[int]]:
    """Order each student's known schools by descending preference score."""
    return {
        i: [school_id for school_id, _ in sorted(student.pref.items(), key=lambda item: -item[1])]
        for i, student in enumerate(students)
    }


def serial_dictatorship(
    students: list[Student],
    schools: list[School],
    priority: MatchingPriority,
    rng: np.random.RandomState,
) -> dict[int, int]:
    """Serial Dictatorship (``random`` or ``by_result`` student ordering)."""
    free_places = {j: schools[j].size for j in range(len(schools))}
    allocation: dict[int, int] = {}
    num_students = len(students)

    if priority == "random":
        order = [int(i) for i in rng.permutation(num_students)]
    elif priority == "by_result":
        scored = [(i, students[i].attr.eval_score()) for i in range(num_students)]
        order = [pair[0] for pair in sorted(scored, key=lambda x: -x[1])]
    else:
        raise ValueError(f"Unsupported priority for SD: {priority!r}")

    for student_idx in order:
        pref_i = students[student_idx].pref
        top_school = -1
        top_value = -1.0
        for school_idx, value in pref_i.items():
            if free_places[school_idx] > 0:
                if value > top_value or (value == top_value and school_idx > top_school):
                    top_value = value
                    top_school = school_idx
        allocation[student_idx] = top_school
        if top_school != -1:
            free_places[top_school] -= 1

    return allocation


def boston_matching(
    students: list[Student],
    schools: list[School],
    priority: MatchingPriority,
    rng: np.random.RandomState,
) -> dict[int, int]:
    """Immediate Acceptance (Boston) mechanism with per-school priority orderings."""
    free_places = {j: schools[j].size for j in range(len(schools))}
    rank_maps = _school_priority_orders(students, schools, priority, rng)
    prefs = _student_preference_lists(students)

    allocation: dict[int, int] = {}
    unassigned = list(range(len(students)))
    round_no = 0

    while unassigned:
        applications: dict[int, list[tuple[int, int]]] = {s_id: [] for s_id in free_places}
        still_active: list[int] = []

        for student_idx in unassigned:
            if len(prefs[student_idx]) > round_no:
                s_id = prefs[student_idx][round_no]
                applications[s_id].append((student_idx, rank_maps[s_id][student_idx]))
                still_active.append(student_idx)

        assigned_this_round: set[int] = set()
        for s_id, applicants in applications.items():
            seats = free_places[s_id]
            if seats <= 0 or not applicants:
                continue
            if seats >= len(applicants):
                accepted = [student_idx for student_idx, _ in applicants]
            else:
                ranks = [rank for _, rank in applicants]
                accepted_pos = np.argpartition(ranks, seats)[:seats]
                accepted = [applicants[pos][0] for pos in accepted_pos]

            for student_idx in accepted:
                allocation[student_idx] = s_id
                free_places[s_id] -= 1
                assigned_this_round.add(student_idx)

        unassigned = [s for s in still_active if s not in assigned_this_round]
        round_no += 1

    return allocation


def deferred_acceptance(
    students: list[Student],
    schools: list[School],
    priority: MatchingPriority,
    rng: np.random.RandomState,
) -> dict[int, int]:
    """Student-proposing Deferred Acceptance (Gale-Shapley) mechanism."""
    rank_maps = _school_priority_orders(students, schools, priority, rng)
    prefs = {i: list(p) for i, p in _student_preference_lists(students).items()}

    unassigned = list(range(len(students)))
    tentative: dict[int, list[tuple[int, int]]] = {s_id: [] for s_id in range(len(schools))}

    while unassigned:
        for student_idx in unassigned:
            if prefs[student_idx]:
                s_id = prefs[student_idx].pop(0)
                tentative[s_id].append((student_idx, rank_maps[s_id][student_idx]))

        next_unassigned: list[int] = []
        for s_id, applicants in tentative.items():
            capacity = schools[s_id].size
            if len(applicants) > capacity:
                ranks = [rank for _, rank in applicants]
                partitioned = np.argpartition(ranks, capacity)
                tentative[s_id] = [applicants[pos] for pos in partitioned[:capacity]]
                next_unassigned.extend(applicants[pos][0] for pos in partitioned[capacity:])

        unassigned = next_unassigned

    allocation: dict[int, int] = {}
    for s_id, admitted in tentative.items():
        for student_idx, _ in admitted:
            allocation[student_idx] = s_id
    return allocation


def boston_same_lottery(
    students: list[Student],
    schools: list[School],
    rng: np.random.RandomState,
) -> dict[int, int]:
    """Boston mechanism where all schools share a single random student lottery."""
    free_places = {j: schools[j].size for j in range(len(schools))}
    order = [int(i) for i in rng.permutation(len(students))]
    prefs = {i: list(p) for i, p in _student_preference_lists(students).items()}
    allocation: dict[int, int] = {}

    while order:
        unmatched: list[int] = []
        for student_idx in order:
            if not prefs[student_idx]:
                continue
            choice = prefs[student_idx][0]
            if free_places[choice] > 0:
                allocation[student_idx] = choice
                free_places[choice] -= 1
            else:
                prefs[student_idx].pop(0)
                if prefs[student_idx]:
                    unmatched.append(student_idx)
        order = unmatched

    return allocation


def run_matching(
    students: list[Student],
    schools: list[School],
    matching: MatchingConfig,
    rng: np.random.RandomState,
) -> dict[int, int]:
    """Dispatch to the configured matching mechanism and priority ordering."""
    if matching.mechanism == "boston_same_lottery":
        return boston_same_lottery(students, schools, rng)
    if matching.mechanism == "sd":
        return serial_dictatorship(students, schools, matching.priority, rng)
    if matching.mechanism == "boston":
        return boston_matching(students, schools, matching.priority, rng)
    if matching.mechanism == "da":
        return deferred_acceptance(students, schools, matching.priority, rng)
    raise ValueError(f"Unknown matching mechanism: {matching.mechanism!r}")
