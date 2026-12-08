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

# Custom configuration
cfg = SimulationConfig(
    num_schools=10,
    num_years=50,
    matching=MatchingConfig(mechanism="da", priority="random"),
    recommender=RecommenderConfig(strategy="knn", k=3, trust=1.0, noise=0.0005),
    interaction=InteractionConfig(attack_level=0.04, num_strategic_schools=1),
    seed=297,
)
result = Simulation(cfg).simulate()
```

### Parameter sweeps

```python
from predictions_mm import paper_experiment_configs, run_experiments
from predictions_mm.analysis import collect_utility_dataframe

configs = paper_experiment_configs(seeds=(97, 9301))
results = run_experiments(configs)
df = collect_utility_dataframe(results)
```

### Best-response equilibrium analysis

```python
from predictions_mm import SimulationConfig, find_equilibria

df = find_equilibria(config=SimulationConfig(), granularity_level=0.25)
```

## Repository layout

| Path | Contents |
|---|---|
| `src/predictions_mm/config.py` | `SimulationConfig`, `RecommenderConfig`, `MatchingConfig`, and `InteractionConfig` |
| `src/predictions_mm/attributes.py` | `Attributes` value object for student and school evaluation criteria |
| `src/predictions_mm/model.py` | `Student`, `School`, and `Market` entities |
| `src/predictions_mm/recommender.py` | Modeling stage: `knn`, `knn_plus`, `default`, `perfect_info`, `default_old` |
| `src/predictions_mm/matching.py` | Matching stage: `sd`, `boston`, `da`, `boston_same_lottery` |
| `src/predictions_mm/simulation.py` | `Simulation`, `SimulationResult`, `run_experiments`, `paper_experiment_configs`, `find_equilibria` |
| `src/predictions_mm/analysis.py` | Result aggregation and plotting utilities |
| `tests/` | `pytest` unit and integration tests |
