"""Core agent-based model entities: Student, School, and Market."""

from __future__ import annotations

import numpy as np
import scipy.stats as stats

from .attributes import Attributes
from .config import SimulationConfig
from .matching import run_matching
from .recommender import recommend_for_student


class Student:
    """A student arriving in a matching round with evaluation attributes and school preferences."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.attr = Attributes.zeros(config.no_eval_attributes, eval_criteria=config.eval_criteria)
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
            self.config.no_eval_attributes,
            self.config.scale_eval_attributes,
            self.config.mu,
            self.config.sigma,
            rng,
            eval_criteria=self.config.eval_criteria,
        )
        for school_index, prestige in known_schools.items():
            self.pref[school_index] = self.investigate_school(prestige, rng)

    def update_pref(
        self,
        rec_schools: dict[int, float],
        schools: list[School],
        rng: np.random.RandomState,
    ) -> None:
        """Blend direct school investigation with recommender predictions."""
        rec_weight = self.config.recommendation_weight
        for school_index, rec_score in rec_schools.items():
            observed = self.investigate_school(schools[school_index].prestige, rng)
            self.pref[school_index] = rec_weight * rec_score + (1.0 - rec_weight) * observed

    def eval_score(self) -> float:
        return self.attr.eval_score()


class School:
    """A school with capacity, attributes, interaction strategy, history, and cumulative utility."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.attr = Attributes.zeros(config.no_eval_attributes, eval_criteria=config.eval_criteria)
        self.size: int = 0
        self.strategy: str = "standard"
        self.misbehaviour_amount: float = config.misbehaviour_pct * config.max_eval_score

        self.prestige: float = 0.0
        # history[year_slot][student_attr] = [graduation_score, count]
        self.history: dict[int, dict[Attributes, list[float | int]]] = {}
        self.utility: float = 0.0

        self.cheap_bound: float = config.cheap_bound
        self.all_strategies: tuple[str, ...] = config.all_strategies

        self.stats: dict[str, list] = {
            f"utility_strategy_{strat}": [] for strat in self.all_strategies
        }
        self.stats["welfare"] = []
        self.stats["average_student"] = []
        for attr_type in config.all_attr_types:
            self.stats[f"welfare{attr_type.id()}"] = []

    def generate(self, rng: np.random.RandomState) -> None:
        """Initialize school attributes, capacity, pre-RS history, and adaptive cheap bound."""
        if self.config.school_attribute_values == "all_max":
            self.attr = Attributes(
                np.ones(self.config.no_eval_attributes, dtype=float)
                * self.config.scale_eval_attributes,
                eval_criteria=self.config.eval_criteria,
            )
        else:
            self.attr = Attributes.sample(
                self.config.no_eval_attributes,
                self.config.scale_eval_attributes,
                self.config.mu,
                self.config.sigma,
                rng,
                eval_criteria=self.config.eval_criteria,
            )

        self.size = self.config.school_capacity
        self.prestige = self.attr.eval_score()

        # Pre-RS history: each school receives random students and applies best_for_student
        for year_slot in range(self.config.no_years_rs):
            self.history[year_slot] = {}
            for _ in range(self.size):
                st_attr = Attributes.sample(
                    self.config.no_eval_attributes,
                    self.config.scale_eval_attributes,
                    self.config.mu,
                    self.config.sigma,
                    rng,
                    eval_criteria=self.config.eval_criteria,
                )
                val_and_cost = self.decision(st_attr)
                if st_attr in self.history[year_slot]:
                    self.history[year_slot][st_attr][1] += 1
                else:
                    self.history[year_slot][st_attr] = [val_and_cost["best_for_student"][0], 1]

        if self.cheap_bound == -1:
            self.cheap_bound = self._compute_adaptive_cheap_bound()

    def _compute_adaptive_cheap_bound(self) -> float:
        """Compute the improving-potential threshold for ``best_for_cheap``."""
        mu = self.config.mu
        sigma = self.config.sigma
        max_rating = self.config.scale_eval_attributes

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

        if self.config.utility_sign == "pos":
            wanted = float(min(self.size, self.config.no_students))
        else:
            wanted = float(
                max(0, self.config.no_students - (self.config.no_schools - 1) * self.size)
            )
            wanted = min(wanted, float(self.size))
        wanted *= self.config.no_schools / (2.0 * self.config.no_students)

        cheap_bound = self.cheap_bound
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

    def _standard_end_attributes(self, student_attributes: Attributes) -> Attributes:
        if self.config.standard_utility_mode == "average":
            vals = (student_attributes.eval + self.attr.eval) / 2.0
        else:
            vals = np.minimum(student_attributes.eval, self.attr.eval)
        return Attributes(vals, eval_criteria=self.config.eval_criteria)

    def decision(
        self,
        student_attributes: Attributes,
        return_utility_if_best: bool = False,
    ) -> dict[str, tuple[float, float]] | float:
        """Compute ``(graduation_score, cost)`` for each strategy, or the best-effort utility."""
        offset = (
            float(self.config.no_eval_attributes * self.config.scale_eval_attributes)
            if self.config.utility_sign == "neg"
            else 0.0
        )

        # 1. standard
        std_attr = self._standard_end_attributes(student_attributes)
        val_and_cost: dict[str, tuple[float, float]] = {
            "standard": (std_attr.eval_score(), offset)
        }

        # 2. best_for_student
        best_eval = std_attr.eval.copy()
        cost = 0.0
        for i in range(len(self.attr.eval)):
            if student_attributes.eval[i] < self.attr.eval[i]:
                cost += float(self.attr.eval[i] - best_eval[i]) * self.config.alpha
                best_eval[i] = self.attr.eval[i]
        best_attr = Attributes(best_eval, eval_criteria=self.config.eval_criteria)
        val_and_cost["best_for_student"] = (best_attr.eval_score(), cost + offset)

        if return_utility_if_best:
            val, total_cost = val_and_cost["best_for_student"]
            return val - total_cost

        # 3. best_for_cheap
        if student_attributes.improving_potential(self.attr) <= self.cheap_bound:
            val_and_cost["best_for_cheap"] = val_and_cost["best_for_student"]
        else:
            cheap_eval = self._standard_end_attributes(student_attributes).eval.copy()
            cost = 0.0
            for i in range(len(self.attr.eval)):
                target = self.attr.eval[i] - self.misbehaviour_amount
                if student_attributes.eval[i] < target:
                    cost += float(target - cheap_eval[i]) * self.config.alpha
                    cheap_eval[i] = target
            cheap_attr = Attributes(cheap_eval, eval_criteria=self.config.eval_criteria)
            val_and_cost["best_for_cheap"] = (cheap_attr.eval_score(), cost + offset)

        return val_and_cost

    def new_school_year(self, student_types: dict[Attributes, int], year_slot: int) -> None:
        """Interact with allocated students, updating utility, prestige, history, and stats."""
        utility = {strat: 0.0 for strat in self.all_strategies}
        self.history[year_slot] = {}

        sum_results = 0.0
        no_students = 0
        average_type = np.zeros(len(self.attr.eval), dtype=float)

        for attr_type in self.config.all_attr_types:
            self.stats[f"welfare{attr_type.id()}"].append(None)

        for attr, count in student_types.items():
            dec = self.decision(attr)
            assert isinstance(dec, dict)

            for strat in self.all_strategies:
                value, cost = dec[strat]
                utility[strat] += (value - cost) * count

                if self.strategy == strat:
                    self.history[year_slot][attr] = [value, count]
                    sum_results += value * count
                    self.stats[f"welfare{attr.id()}"][-1] = (value, count)

            no_students += count
            average_type += attr.eval * count

        self.utility += utility[self.strategy]
        self.prestige = sum_results / no_students

        for strat in self.all_strategies:
            self.stats[f"utility_strategy_{strat}"].append(utility[strat])
        self.stats["welfare"].append(sum_results)
        self.stats["average_student"].append(average_type / no_students)


class Market:
    """Two-sided school choice market with recommender-mediated preference formation."""

    def __init__(
        self,
        config: SimulationConfig,
        rng: np.random.RandomState | None = None,
    ) -> None:
        self.config = config
        self.rng = rng if rng is not None else np.random.RandomState(config.random_seed_no)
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
        for _ in range(self.config.no_schools):
            school = School(self.config)
            school.generate(self.rng)
            self.schools.append(school)
        self.update_known_density()

    def generate_students_one_year(self) -> list[Student]:
        """Generate one cohort of students with initial preferences over known schools."""
        students: list[Student] = []
        school_indices = list(range(len(self.schools)))
        no_known = self.config.no_known_schools

        for _ in range(self.config.no_students):
            student = Student(self.config)
            known_indices = self.rng.choice(
                school_indices,
                no_known,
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
        for _ in range(self.config.no_years):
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
            matching_algorithm=self.config.matching_algorithm,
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

        year_slot = year_no % self.config.no_years_rs
        for school_idx, student_types in allocated_students.items():
            if student_types:
                self.schools[school_idx].new_school_year(student_types, year_slot)
            else:
                for stat_values in self.schools[school_idx].stats.values():
                    stat_values.append(-1)

        self.update_known_density()
        self.age += 1
