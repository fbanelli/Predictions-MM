"""Core agent-based model entities: Student, School, and Market."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.stats as stats

from .attributes import Attributes
from .config import SchoolStrategy, SimulationConfig
from .matching import run_matching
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
    """A school with capacity, attributes, interaction strategy, history, and cumulative utility."""

    def __init__(self, config: SimulationConfig, school_id: int = 0) -> None:
        self.config = config
        self.id: int = school_id
        self.attr = Attributes.zeros(config.num_attributes)
        self.size: int = 0
        self.strategy: SchoolStrategy = "baseline"
        self.attack_level: float = config.interaction.attack_level
        self.attack_amount: float = self.attack_level * config.max_eval_score

        self.prestige: float = 0.0
        # history[year_slot][student_attr] = (graduation_score, count)
        self.history: dict[int, dict[Attributes, tuple[float, int]]] = {}
        self.utility: float = 0.0

        self.cheap_bound: float | None = config.interaction.cheap_bound
        self.all_strategies: tuple[SchoolStrategy, ...] = config.all_strategies

        self.yearly_records: list[dict[str, Any]] = []
        self.welfare_by_type_records: list[dict[str, Any]] = []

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
                val_and_cost = self.decision(st_attr)
                if st_attr in self.history[year_slot]:
                    prev_val, prev_count = self.history[year_slot][st_attr]
                    self.history[year_slot][st_attr] = (prev_val, prev_count + 1)
                else:
                    self.history[year_slot][st_attr] = (val_and_cost["truthful"][0], 1)

        if self.cheap_bound is None:
            self.cheap_bound = self._compute_adaptive_cheap_bound()

    def _compute_adaptive_cheap_bound(self) -> float:
        """Compute the improving-potential threshold for strategic interaction."""
        mu = self.config.student_mu
        sigma = self.config.student_sigma
        max_rating = self.config.attribute_scale

        attr_pr_dist: dict[Attributes, tuple[float, int]] = {}
        max_dist = 0
        for attr in self.config.all_attr_types:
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
            d = int(attr.improving_potential(self.attr))
            max_dist = max(max_dist, d)
            attr_pr_dist[attr] = (pr, d)

        dist_pr = {
            d: sum(pr for pr, dist in attr_pr_dist.values() if dist == d)
            for d in range(max_dist + 1)
        }

        if not self.config.interaction.negative_utility:
            wanted = float(min(self.size, self.config.num_students))
        else:
            wanted = float(
                max(0, self.config.num_students - (self.config.num_schools - 1) * self.size)
            )
            wanted = min(wanted, float(self.size))
        wanted *= self.config.num_schools / (2.0 * self.config.num_students)

        cheap_bound = 0.0
        pr_so_far = 0.0
        for d in range(max_dist + 1):
            if pr_so_far < wanted:
                pr_so_far += dist_pr[d]
                cheap_bound = float(d)
            else:
                break
        return cheap_bound

    def eval_score(self) -> float:
        return self.attr.eval_score()

    def _baseline_end_attributes(self, student_attributes: Attributes) -> Attributes:
        if self.config.interaction.baseline_outcome == "average":
            vals = (student_attributes.eval + self.attr.eval) / 2.0
        else:
            vals = np.minimum(student_attributes.eval, self.attr.eval)
        return Attributes(vals)

    def decision(
        self,
        student_attributes: Attributes,
    ) -> dict[SchoolStrategy, tuple[float, float]]:
        """Compute ``(graduation_score, cost)`` for each strategy."""
        interaction = self.config.interaction
        offset = (
            float(self.config.num_attributes * self.config.attribute_scale)
            if interaction.negative_utility
            else 0.0
        )

        # 1. baseline (zero extra effort)
        base_attr = self._baseline_end_attributes(student_attributes)
        val_and_cost: dict[SchoolStrategy, tuple[float, float]] = {
            "baseline": (base_attr.eval_score(), offset)
        }

        # 2. truthful (1-step optimal: bring student up to school's level)
        truthful_eval = base_attr.eval.copy()
        cost = 0.0
        for i in range(len(self.attr.eval)):
            if student_attributes.eval[i] < self.attr.eval[i]:
                cost += float(self.attr.eval[i] - truthful_eval[i]) * interaction.cost_factor
                truthful_eval[i] = self.attr.eval[i]
        truthful_attr = Attributes(truthful_eval)
        val_and_cost["truthful"] = (truthful_attr.eval_score(), cost + offset)

        # 3. strategic (adversarial interaction attack on expensive students)
        bound = 0.0 if self.cheap_bound is None else self.cheap_bound
        if student_attributes.improving_potential(self.attr) <= bound:
            val_and_cost["strategic"] = val_and_cost["truthful"]
        else:
            strat_eval = self._baseline_end_attributes(student_attributes).eval.copy()
            cost = 0.0
            for i in range(len(self.attr.eval)):
                target = self.attr.eval[i] - self.attack_amount
                if student_attributes.eval[i] < target:
                    cost += float(target - strat_eval[i]) * interaction.cost_factor
                    strat_eval[i] = target
            strat_attr = Attributes(strat_eval)
            val_and_cost["strategic"] = (strat_attr.eval_score(), cost + offset)

        return val_and_cost

    def truthful_utility(self, student_attributes: Attributes) -> float:
        """One-step utility the school earns by interacting truthfully with a student."""
        val, total_cost = self.decision(student_attributes)["truthful"]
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
                "utility_baseline": 0.0,
                "utility_truthful": 0.0,
                "utility_strategic": 0.0,
                "average_student_score": np.nan,
            }
        )

    def new_school_year(self, student_types: dict[Attributes, int], year_no: int) -> None:
        """Interact with allocated students, updating utility, prestige, history, and records."""
        if not student_types:
            self.record_empty_year(year_no)
            return

        year_slot = year_no % self.config.recommender.history_years
        utility = {strat: 0.0 for strat in self.all_strategies}
        self.history[year_slot] = {}

        sum_results = 0.0
        num_students = 0
        sum_entry_scores = 0.0

        for attr, count in student_types.items():
            dec = self.decision(attr)

            for strat in self.all_strategies:
                value, cost = dec[strat]
                utility[strat] += (value - cost) * count

                if self.strategy == strat:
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

            num_students += count
            sum_entry_scores += attr.eval_score() * count

        self.utility += utility[self.strategy]
        self.prestige = sum_results / num_students

        self.yearly_records.append(
            {
                "year": year_no,
                "school_id": self.id,
                "strategy": self.strategy,
                "num_students": num_students,
                "welfare": sum_results,
                "mean_welfare": sum_results / num_students,
                "utility_baseline": utility["baseline"],
                "utility_truthful": utility["truthful"],
                "utility_strategic": utility["strategic"],
                "average_student_score": sum_entry_scores / num_students,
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
    ) -> dict[int, float]:
        """Compute recommender predictions for a student."""
        return recommend_for_student(
            st_attr=st_attr,
            st_pref=st_pref,
            schools=self.schools,
            config=self.config,
            year_no=year_no,
            rng=self.rng,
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

        for student in self.students:
            rec = self.recommendation(student.attr, student.pref, year_no)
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
            self.schools[school_idx].new_school_year(student_types, year_no)

        self.update_known_density()
        self.age += 1
