"""Core agent-based model entities: Student, School, and Market."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import numpy as np

from .attributes import Attributes
from .config import SchoolStrategy, SimulationConfig
from .matching import run_matching
from .policy import (
    HistorySnapshot,
    MarketInfo,
    SchoolObservation,
    SchoolPolicy,
    ThresholdAttackPolicy,
    TruthfulPolicy,
    compute_adaptive_cheap_bound,
)
from .recommender import recommend_for_student


class Student:
    """A student arriving in a matching round with evaluation attributes and school preferences."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.attr = Attributes.zeros(config.num_attributes)
        self.pref: dict[int, float] = {}

    def investigate_school(self, prestige: float, rng: np.random.RandomState) -> float:
        """Noisy student observation of a school's true prestige."""
        noise = self.config.student_obs_noise
        score = prestige + (rng.random() * 2.0 - 1.0) * noise
        epsilon = rng.random() * min(noise / 10.0, 1e-6)
        return float(min(max(score, 0.0), self.config.max_eval_score) + epsilon)

    def generate(self, known_schools: dict[int, float], rng: np.random.RandomState) -> None:
        """Sample student attributes and initialize preferences over known schools."""
        self.attr = Attributes.sample(
            self.config.num_attributes,
            self.config.attribute_scale,
            self.config.student_mu,
            self.config.student_sigma,
            rng,
        )
        for school_index, prestige in known_schools.items():
            self.pref[school_index] = self.investigate_school(prestige, rng)

    def update_pref(
        self,
        rec_schools: dict[int, float],
        schools: list[School],
        rng: np.random.RandomState,
    ) -> None:
        """Blend direct school investigation with recommender predictions using ``trust``."""
        trust = self.config.recommender.trust
        for school_index, rec_score in rec_schools.items():
            observed = self.investigate_school(schools[school_index].prestige, rng)
            self.pref[school_index] = trust * rec_score + (1.0 - trust) * observed

    def eval_score(self) -> float:
        return self.attr.eval_score()


class School:
    """A school with capacity, attributes, pluggable policy, history, and cumulative utility."""

    def __init__(
        self,
        config: SimulationConfig,
        school_id: int = 0,
        policy: SchoolPolicy | None = None,
    ) -> None:
        self.config = config
        self.id: int = school_id
        self.attr = Attributes.zeros(config.num_attributes)
        self.size: int = 0
        self.policy: SchoolPolicy = policy if policy is not None else TruthfulPolicy()

        self.prestige: float = 0.0
        # history[year_slot][student_attr] = (graduation_score, count)
        self.history: dict[int, dict[Attributes, tuple[float, int]]] = {}
        self.utility: float = 0.0

        self.cheap_bound: float | None = config.interaction.cheap_bound
        self.all_strategies: tuple[SchoolStrategy, ...] = config.all_strategies

        self.yearly_records: list[dict[str, Any]] = []
        self.welfare_by_type_records: list[dict[str, Any]] = []

    @property
    def strategy(self) -> str:
        """Label of the school's active policy."""
        return self.policy.name

    @property
    def attack_level(self) -> float:
        """Attack level if using ``ThresholdAttackPolicy``, else ``0.0``."""
        if isinstance(self.policy, ThresholdAttackPolicy):
            return self.policy.attack_level
        return 0.0

    def market_info(self) -> MarketInfo:
        """Build static ``MarketInfo`` for this school."""
        return MarketInfo(
            school_id=self.id,
            num_schools=self.config.num_schools,
            school_capacity=self.size if self.size > 0 else self.config.school_capacity,
            num_students=self.config.num_students,
            num_years=self.config.num_years,
            school_attributes=self.attr.eval,
            attribute_scale=self.config.attribute_scale,
            student_mu=self.config.student_mu,
            student_sigma=self.config.student_sigma,
            cost_factor=self.config.interaction.cost_factor,
            cost_exponent=self.config.interaction.cost_exponent,
            negative_utility=self.config.interaction.negative_utility,
            baseline_outcome=self.config.interaction.baseline_outcome,
            history_years=self.config.recommender.history_years,
        )

    def set_policy(self, policy: SchoolPolicy) -> None:
        """Attach a policy and initialize it with this school's ``MarketInfo``."""
        self.policy = policy
        self.policy.reset(self.market_info())

    def generate(self, rng: np.random.RandomState) -> None:
        """Initialize school attributes, capacity, pre-RS history, and adaptive cheap bound."""
        if self.config.interaction.school_attributes == "all_max":
            self.attr = Attributes(
                np.ones(self.config.num_attributes, dtype=float) * self.config.attribute_scale
            )
        else:
            self.attr = Attributes.sample(
                self.config.num_attributes,
                self.config.attribute_scale,
                self.config.student_mu,
                self.config.student_sigma,
                rng,
            )

        self.size = self.config.school_capacity
        self.prestige = self.attr.eval_score()

        # Pre-RS history: each school receives random students and interacts truthfully
        for year_slot in range(self.config.recommender.history_years):
            self.history[year_slot] = {}
            for _ in range(self.size):
                st_attr = Attributes.sample(
                    self.config.num_attributes,
                    self.config.attribute_scale,
                    self.config.student_mu,
                    self.config.student_sigma,
                    rng,
                )
                val, _ = self.evaluate_outcome(st_attr, self.attr.eval)
                if st_attr in self.history[year_slot]:
                    prev_val, prev_count = self.history[year_slot][st_attr]
                    self.history[year_slot][st_attr] = (prev_val, prev_count + 1)
                else:
                    self.history[year_slot][st_attr] = (val, 1)

        if self.cheap_bound is None:
            self.cheap_bound = compute_adaptive_cheap_bound(self.market_info())

        self.policy.reset(self.market_info())

    def eval_score(self) -> float:
        return self.attr.eval_score()

    def _baseline_end_attributes(self, student_attributes: Attributes) -> Attributes:
        if self.config.interaction.baseline_outcome == "average":
            vals = (student_attributes.eval + self.attr.eval) / 2.0
        else:
            vals = np.minimum(student_attributes.eval, self.attr.eval)
        return Attributes(vals)

    def evaluate_outcome(
        self,
        student_attributes: Attributes,
        target_outcome: float | np.ndarray,
    ) -> tuple[float, float]:
        """Clip ``target_outcome`` to legal bounds and return ``(graduation_score, total_cost)``."""
        interaction = self.config.interaction
        baseline_eval = self._baseline_end_attributes(student_attributes).eval
        upper_eval = np.maximum(baseline_eval, self.attr.eval)

        target_arr = np.broadcast_to(
            np.asarray(target_outcome, dtype=float), baseline_eval.shape
        )
        end_eval = np.clip(target_arr, baseline_eval, upper_eval)

        improvement = end_eval - baseline_eval
        effort_cost = float(
            interaction.cost_factor * np.sum(improvement**interaction.cost_exponent)
        )
        offset = (
            float(self.config.num_attributes * self.config.attribute_scale)
            if interaction.negative_utility
            else 0.0
        )
        return Attributes(end_eval).eval_score(), effort_cost + offset

    def decision(
        self,
        student_attributes: Attributes,
    ) -> dict[SchoolStrategy, tuple[float, float]]:
        """Compute ``(graduation_score, cost)`` for the three canonical reference strategies."""
        base_eval = self._baseline_end_attributes(student_attributes).eval
        baseline = self.evaluate_outcome(student_attributes, base_eval)
        truthful = self.evaluate_outcome(student_attributes, self.attr.eval)

        bound = 0.0 if self.cheap_bound is None else self.cheap_bound
        if student_attributes.improving_potential(self.attr) <= bound:
            strategic = truthful
        else:
            attack_amount = self.config.interaction.attack_level * self.config.max_eval_score
            strategic = self.evaluate_outcome(student_attributes, self.attr.eval - attack_amount)

        return {
            "baseline": baseline,
            "truthful": truthful,
            "strategic": strategic,
        }

    def policy_outcome(
        self,
        student_attributes: Attributes,
        year_no: int,
        public_history: HistorySnapshot,
        cohort_size: int = 1,
    ) -> tuple[float, float]:
        """Query the school's active ``SchoolPolicy`` and return ``(graduation_score, cost)``."""
        obs = SchoolObservation(
            year=year_no,
            student_attributes=student_attributes,
            baseline_attributes=self._baseline_end_attributes(student_attributes),
            cohort_size=cohort_size,
            public_history=public_history,
            market=self.market_info(),
        )
        target = self.policy.decide(obs)
        return self.evaluate_outcome(student_attributes, target)

    def truthful_utility(self, student_attributes: Attributes) -> float:
        """One-step utility the school earns by interacting truthfully with a student."""
        val, total_cost = self.evaluate_outcome(student_attributes, self.attr.eval)
        return val - total_cost

    def record_empty_year(self, year_no: int) -> None:
        """Record a year in which no students were allocated to this school."""
        year_slot = year_no % self.config.recommender.history_years
        self.history[year_slot] = {}
        self.yearly_records.append(
            {
                "year": year_no,
                "school_id": self.id,
                "strategy": self.strategy,
                "num_students": 0,
                "welfare": 0.0,
                "mean_welfare": np.nan,
                "utility": 0.0,
                "utility_baseline": 0.0,
                "utility_truthful": 0.0,
                "utility_strategic": 0.0,
                "average_student_score": np.nan,
            }
        )

    def new_school_year(
        self,
        student_types: dict[Attributes, int],
        year_no: int,
        public_history: HistorySnapshot = (),
    ) -> None:
        """Interact with allocated students using ``self.policy`` and record yearly metrics."""
        if not student_types:
            self.record_empty_year(year_no)
            return

        year_slot = year_no % self.config.recommender.history_years
        ref_utility = {strat: 0.0 for strat in self.all_strategies}
        actual_utility = 0.0
        self.history[year_slot] = {}

        cohort_size = sum(student_types.values())
        sum_results = 0.0
        sum_entry_scores = 0.0

        for attr, count in student_types.items():
            # Active policy decision
            value, cost = self.policy_outcome(
                attr,
                year_no=year_no,
                public_history=public_history,
                cohort_size=cohort_size,
            )
            actual_utility += (value - cost) * count
            self.history[year_slot][attr] = (value, count)
            sum_results += value * count
            self.welfare_by_type_records.append(
                {
                    "year": year_no,
                    "school_id": self.id,
                    "attr_id": attr.id(),
                    "attr_score": attr.eval_score(),
                    "outcome": value,
                    "count": count,
                }
            )

            # Reference counterfactual utilities for analysis
            ref_dec = self.decision(attr)
            for strat in self.all_strategies:
                ref_val, ref_cost = ref_dec[strat]
                ref_utility[strat] += (ref_val - ref_cost) * count

            sum_entry_scores += attr.eval_score() * count

        self.utility += actual_utility
        self.prestige = sum_results / cohort_size

        self.yearly_records.append(
            {
                "year": year_no,
                "school_id": self.id,
                "strategy": self.strategy,
                "num_students": cohort_size,
                "welfare": sum_results,
                "mean_welfare": sum_results / cohort_size,
                "utility": actual_utility,
                "utility_baseline": ref_utility["baseline"],
                "utility_truthful": ref_utility["truthful"],
                "utility_strategic": ref_utility["strategic"],
                "average_student_score": sum_entry_scores / cohort_size,
            }
        )


class Market:
    """Two-sided school choice market with recommender-mediated preference formation."""

    def __init__(
        self,
        config: SimulationConfig,
        rng: np.random.RandomState | None = None,
    ) -> None:
        self.config = config
        self.rng = rng if rng is not None else np.random.RandomState(config.seed)
        self.students: list[Student] = []
        self.schools: list[School] = []
        self.future_students: list[list[Student]] = []
        self.age: int = 0
        self.known_density: np.ndarray = np.array([], dtype=float)

    def public_history_snapshot(self) -> HistorySnapshot:
        """Return a read-only snapshot of every school's recent interaction history."""
        return tuple(
            MappingProxyType(
                {slot: MappingProxyType(dict(entries)) for slot, entries in school.history.items()}
            )
            for school in self.schools
        )

    def update_known_density(self) -> None:
        """Compute probability distribution for initial school awareness from school prestige."""
        max_score = self.config.max_eval_score
        weights = np.array(
            [2.0 ** ((s.prestige / max_score) * 10.0) for s in self.schools],
            dtype=float,
        )
        self.known_density = weights / weights.sum()

    def generate_schools(self) -> None:
        """Create initial schools and compute initial awareness probabilities."""
        self.schools = []
        for school_id in range(self.config.num_schools):
            school = School(self.config, school_id=school_id)
            school.generate(self.rng)
            self.schools.append(school)
        self.update_known_density()

    def generate_students_one_year(self) -> list[Student]:
        """Generate one cohort of students with initial preferences over known schools."""
        students: list[Student] = []
        school_indices = list(range(len(self.schools)))
        num_known = self.config.num_known_schools

        for _ in range(self.config.num_students):
            student = Student(self.config)
            known_indices = self.rng.choice(
                school_indices,
                num_known,
                replace=False,
                p=self.known_density,
            )
            known_schools = {int(j): self.schools[int(j)].prestige for j in known_indices}
            student.generate(known_schools, self.rng)
            students.append(student)

        self.students = students
        return students

    def generate_students(self) -> None:
        """Pre-generate yearly student cohorts so identical seeds produce identical cohorts."""
        self.future_students = []
        for _ in range(self.config.num_years):
            self.future_students.append(self.generate_students_one_year())
        self.students = []

    def generate(self) -> None:
        """Initialize schools and pre-generate all yearly student cohorts."""
        self.generate_schools()
        self.generate_students()

    def recommendation(
        self,
        st_attr: Attributes,
        st_pref: dict[int, float],
        year_no: int,
        public_history: HistorySnapshot | None = None,
    ) -> dict[int, float]:
        """Compute recommender predictions for a student."""
        return recommend_for_student(
            st_attr=st_attr,
            st_pref=st_pref,
            schools=self.schools,
            config=self.config,
            year_no=year_no,
            rng=self.rng,
            public_history=public_history,
        )

    def matching_alg(self) -> dict[int, int]:
        """Run the configured matching mechanism for the current student cohort."""
        return run_matching(
            students=self.students,
            schools=self.schools,
            matching=self.config.matching,
            rng=self.rng,
        )

    def iterate_once(self, year_no: int) -> None:
        """Run one year of the market: recommend, match, interact, and update awareness."""
        self.students = self.future_students[year_no]
        history_snapshot = self.public_history_snapshot()

        for student in self.students:
            rec = self.recommendation(student.attr, student.pref, year_no, history_snapshot)
            student.update_pref(rec, self.schools, self.rng)

        allocation = self.matching_alg()

        allocated_students: dict[int, dict[Attributes, int]] = {
            j: {} for j in range(len(self.schools))
        }
        for student_idx, school_idx in allocation.items():
            if school_idx != -1:
                attr = self.students[student_idx].attr
                allocated_students[school_idx][attr] = (
                    allocated_students[school_idx].get(attr, 0) + 1
                )

        for school_idx, student_types in allocated_students.items():
            self.schools[school_idx].new_school_year(student_types, year_no, history_snapshot)

        self.update_known_density()
        self.age += 1
