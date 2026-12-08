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

# From the default config.csv
sim = Simulation("config.csv")
results = sim.simulate()

# Or programmatically via SimulationConfig
cfg = SimulationConfig(no_schools=10, matching_algorithm="DA-random", no_years=50)
results = Simulation(config=cfg).simulate()
```

### Batch experiments

```python
from predictions_mm import configs_ve, generate_config_csvs, run_sims

base, changing, var_lists = configs_ve()
generate_config_csvs(base, changing, var_lists, path="Simulation_results", no_folders=1)
run_sims("Simulation_results/file_names1.txt")
```

### Best-response equilibrium analysis

```python
from predictions_mm import find_equilibria

df = find_equilibria(granularity_level=0.25, file_name="config.csv")
```

## Repository layout

| Path | Contents |
|---|---|
| `config.csv` | Default simulation parameters with descriptions |
| `src/predictions_mm/config.py` | `SimulationConfig` dataclass, CSV I/O, validation, and attribute distance tables |
| `src/predictions_mm/attributes.py` | `Attributes` value object for student and school evaluation criteria |
| `src/predictions_mm/model.py` | `Student`, `School`, and `Market` entities |
| `src/predictions_mm/recommender.py` | Recommender strategies (`KNN`, `KNN+`, `default`, `perfect_info`, `default_old`) |
| `src/predictions_mm/matching.py` | Matching mechanisms (`SD`, `Boston`, `DA`, `Boston_same_lottery`) |
| `src/predictions_mm/simulation.py` | `Simulation`, batch runners, `find_equilibria`, and experiment grid generation |
| `src/predictions_mm/analysis.py` | Result aggregation and plotting utilities |
| `tests/` | `pytest` unit and integration tests |
