"""Agent-based simulation for repeated two-sided school choice with recommender systems."""

from .attributes import Attributes
from .config import ALL_STRATEGIES, SimulationConfig
from .matching import (
    boston_matching,
    boston_same_lottery,
    deferred_acceptance,
    run_matching,
    serial_dictatorship,
)
from .model import Market, School, Student
from .recommender import predict_school_outcome, recommend_for_student
from .simulation import (
    DEFAULT_SEEDS,
    Simulation,
    find_equilibria,
    paper_experiment_configs,
    run_experiments,
)

__all__ = [
    "ALL_STRATEGIES",
    "DEFAULT_SEEDS",
    "Attributes",
    "Market",
    "School",
    "Simulation",
    "SimulationConfig",
    "Student",
    "boston_matching",
    "boston_same_lottery",
    "deferred_acceptance",
    "find_equilibria",
    "paper_experiment_configs",
    "predict_school_outcome",
    "recommend_for_student",
    "run_experiments",
    "run_matching",
    "serial_dictatorship",
]
