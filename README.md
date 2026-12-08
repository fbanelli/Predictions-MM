# Strategic Behavior in Two-sided Matching Markets with Prediction-enhanced Preference-formation

An agent-based simulation for repeated school choice investigating the effects of adversarial interaction attacks on schools and students.

For detailed information on the model, see the paper *"Strategic Behavior in Two-sided Matching Markets with Prediction-enhanced Preference-formation"*.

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

### Running a single simulation

```python
from predictions_mm import Simulation, SimulationConfig

# Default configuration
results = Simulation().simulate()

# Custom configuration
cfg = SimulationConfig(no_schools=10, matching_algorithm="DA-random", no_years=50)
results = Simulation(cfg).simulate()
```

### Parameter sweeps

```python
from predictions_mm import paper_experiment_configs, run_experiments
from predictions_mm.analysis import collect_utility_dataframe

configs = paper_experiment_configs(seeds=(97, 9301))
sims = run_experiments(configs)
df = collect_utility_dataframe(sims)
```

### Best-response equilibrium analysis

```python
from predictions_mm import SimulationConfig, find_equilibria

df = find_equilibria(config=SimulationConfig(), granularity_level=0.25)
```

## Repository layout

| Path | Contents |
|---|---|
| `src/predictions_mm/config.py` | `SimulationConfig` dataclass, validation, and attribute distance tables |
| `src/predictions_mm/attributes.py` | `Attributes` value object for student and school evaluation criteria |
| `src/predictions_mm/model.py` | `Student`, `School`, and `Market` entities |
| `src/predictions_mm/recommender.py` | Recommender strategies (`KNN`, `KNN+`, `default`, `perfect_info`, `default_old`) |
| `src/predictions_mm/matching.py` | Matching mechanisms (`SD`, `Boston`, `DA`, `Boston_same_lottery`) |
| `src/predictions_mm/simulation.py` | `Simulation`, `run_experiments`, `paper_experiment_configs`, and `find_equilibria` |
| `src/predictions_mm/analysis.py` | Result aggregation and plotting utilities |
| `tests/` | `pytest` unit and integration tests |
