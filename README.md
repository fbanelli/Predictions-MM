# Strategic Behavior in Two-sided Matching Markets with Recommendation-enhanced Preference-formation

An agent-based simulation for repeated school choice investigating the effects of adversarial interaction attacks on schools and students (Ionescu, Du, Joseph, and Hannák, NeurIPS 2023).

## Setup

Requires Python `>=3.10` and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
```

Run tests and linter:

```bash
uv run pytest
uv run ruff check src tests
```

## Usage

Configuration is structured around the paper's three stages: **Modeling** (`RecommenderConfig`), **Matching** (`MatchingConfig`), and **Interacting** (`InteractionConfig`).

### Running a single simulation

```python
from predictions_mm import (
    InteractionConfig,
    MatchingConfig,
    RecommenderConfig,
    Simulation,
    SimulationConfig,
)

# Default configuration
result = Simulation().simulate()
result.schools          # 1 row per school (strategy, utility, final_prestige)
result.yearly           # 1 row per (year, school_id)
result.welfare_by_type  # 1 row per (year, school_id, attr_id)

# Custom configuration (e.g. quadratic effort cost)
cfg = SimulationConfig(
    num_schools=10,
    num_years=50,
    matching=MatchingConfig(mechanism="da", priority="random"),
    recommender=RecommenderConfig(strategy="knn", k=3, trust=1.0, noise=0.0005),
    interaction=InteractionConfig(cost_factor=0.95, cost_exponent=2.0, attack_level=0.04),
    seed=297,
)
result = Simulation(cfg).simulate()
```

### Custom school policies

Schools accept any `SchoolPolicy` (or subclass of `BasePolicy`), receiving `SchoolObservation` (including read-only `public_history` and `MarketInfo`):

```python
from predictions_mm import BasePolicy, SchoolObservation, Simulation, SimulationConfig, TruthfulPolicy

class MyPolicy(BasePolicy):
    name = "my_policy"

    def decide(self, obs: SchoolObservation) -> float:
        # Return target graduation score; clipped to [baseline, school_attributes] by the simulator
        return float(obs.baseline_attributes.eval_score())

cfg = SimulationConfig(num_schools=2, school_capacity=10, num_students=20)
result = Simulation(cfg).simulate(policies=[TruthfulPolicy(), MyPolicy()])
```

### Parameter sweeps & equilibrium search

```python
from predictions_mm import SimulationConfig, find_equilibria, paper_experiment_configs, run_experiments
from predictions_mm.analysis import collect_utility_dataframe

results = run_experiments(paper_experiment_configs(seeds=(97, 9301)))
df = collect_utility_dataframe(results)

eq_df = find_equilibria(config=SimulationConfig(), granularity_level=0.25)
```

## Repository layout

| Path | Contents |
|---|---|
| `src/predictions_mm/config.py` | `SimulationConfig`, `RecommenderConfig`, `MatchingConfig`, and `InteractionConfig` |
| `src/predictions_mm/policy.py` | `SchoolPolicy`, `BasePolicy`, `MarketInfo`, `SchoolObservation`, and built-in policies |
| `src/predictions_mm/attributes.py` | `Attributes` value object for student and school evaluation criteria |
| `src/predictions_mm/model.py` | `Student`, `School`, and `Market` entities |
| `src/predictions_mm/recommender.py` | Modeling stage: `knn`, `knn_plus`, `default`, `perfect_info`, `default_old` |
| `src/predictions_mm/matching.py` | Matching stage: `sd`, `boston`, `da`, `boston_same_lottery` |
| `src/predictions_mm/simulation.py` | `Simulation`, `SimulationResult`, `run_experiments`, `paper_experiment_configs`, `find_equilibria` |
| `src/predictions_mm/analysis.py` | Result aggregation and plotting utilities |
| `tests/` | `pytest` unit and integration tests |
