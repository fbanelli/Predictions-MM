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
    configs_ve,
    find_equilibria,
    generate_config_csvs,
    run_sim,
    run_sims,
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
    "configs_ve",
    "deferred_acceptance",
    "find_equilibria",
    "generate_config_csvs",
    "predict_school_outcome",
    "recommend_for_student",
    "run_matching",
    "run_sim",
    "run_sims",
    "serial_dictatorship",
]
