# RL-ALNS for Marine Debris Collection

Research code for a marine-debris collection routing problem using Adaptive Large
Neighborhood Search (ALNS). The project compares three operator-selection policies
under a shared benchmark, objective function, feasibility model, and experiment
budget:

- `ALNS`: uniform random destroy--repair operator selection.
- `ALNS-Ada`: adaptive roulette selection using historical operator scores.
- `ALNS-Q`: state-aware Q-learning-assisted operator selection.

The repository is structured for reproducible thesis/paper experiments and for
clear inspection by other researchers or internship reviewers.

[Run a small example](#small-local-smoke-run) · [Experiment protocol](docs/REPRODUCIBILITY.md)

## Experiment at a glance

The solver compares three ways of choosing a destroy–repair pair inside the same routing search. The benchmark uses synthetic instances with vessel capacity, fuel and time-window constraints. The time-budget runner defaults to five seconds per debris point for each independent run.

Use the [paper experiment protocol](#paper-experiment-protocol) for the protocol and reporting rules. Compare policies by cost or relative gap on the same instance. The archived thesis snapshots and the current runner cover different instance sets, so report each result with the configuration that produced it.

### Small, local smoke run

```bash
python scripts/run_exp3_time_budget.py --datasets test/10_normal/marine_debris_10_normal_01.csv --algorithms ALNS,ALNS-Ada,ALNS-Q --runs 1 --workers 1 --seconds-per-debris 0.1 --max-iterations 10 --skip-summary --output-dir results/portfolio_smoke
```

This checks the runner and CSV output. Use the full protocol to compare solution quality.

The following example used `marine_debris_10_normal_01.csv`, one run per policy, a one-second limit and a ten-iteration cap. All three runs reached the iteration cap and produced feasible solutions. The runner assigns a distinct seed to each policy.

| Policy | Final cost |
| --- | ---: |
| ALNS | 2552.74 |
| ALNS-Ada | 2534.47 |
| ALNS-Q | 2585.18 |


## Highlights

- Implements a complete ALNS framework for capacitated, time-windowed marine
  debris collection with fuel, labor, rental, and penalty components.
- Provides reusable destroy and repair operators, including spatial, temporal,
  route-structure, and regret-based neighborhoods.
- Includes deterministic synthetic benchmark generation and fixed experiment
  protocols.
- Supports resumable multi-seed experiment runs via stable CSV outputs.
- Contains regression tests for core evaluation, ALNS variants, and the
  time-budgeted experiment workflow.

## Repository Layout

```text
.
+-- main.py                         # Main experiment runner
+-- config.py                       # Dataset, fleet, cost, and algorithm settings
+-- benchmark_marine_debris/         # Published synthetic benchmark data
+-- experiments/paper/               # Reproducible paper/thesis experiment scripts
+-- scripts/                         # Benchmark generation and result summaries
+-- src/
|   +-- algorithms/                  # ALNS, adaptive ALNS, and RL-assisted ALNS
|   +-- core/                        # Experiment utilities and run metadata
|   +-- operators/                   # Destroy, repair, and scale operators
|   +-- utils/                       # Data loading, fitness, initialization, output
+-- tests/                           # Regression and integration tests
```

Generated outputs are written under `results/` and are ignored by Git.

## Environment

Requirements:

- Python 3.10+
- PowerShell for the provided Windows experiment scripts

Set up a local environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the test suite:

```powershell
python -m pytest tests -q
```

Run a quick smoke validation:

```powershell
python tests\quick_validation.py
```

## Quick Start

Run the default comparison on the validation/test instances:

```powershell
python main.py
```

Run a one-iteration smoke experiment:

```powershell
$env:MAIN_DATASETS='train/50_clustered_outliers/marine_debris_50_clustered_outliers_04.csv'
$env:MAIN_ALGORITHMS='ALNS'
$env:MAIN_NUM_RUNS='1'
$env:MAIN_ALNS_ITERATIONS='1'
python main.py
```

By default, `main.py` evaluates `ALNS`, `ALNS-Ada`, and `ALNS-Q`.

## Benchmark and Data Protocol

The reported protocol uses:

- `benchmark_marine_debris/datasets/`
- `benchmark_marine_debris/distance/`

The experiment scripts set these paths automatically, so `config.py` does not
need to be edited before each run.

Default split for `50_clustered_outliers`:

- Calibration: `04-10` under `train/`
- Validation: `03`
- Test: `01-02`

Each dataset CSV must have a matching distance matrix named:

```text
distance_matrix_<dataset_key>.npy
```

To regenerate the benchmark with fixed seeds:

```powershell
python scripts\generate_benchmark.py
```

## Main Configuration Knobs

Important environment variables:

- `MAIN_DATASETS`: comma-separated dataset list.
- `MAIN_ALGORITHMS`: selected policies from `ALNS`, `ALNS-Ada`, `ALNS-Q`.
- `MAIN_NUM_RUNS`: independent runs per policy-instance pair.
- `MAIN_WORKERS`: number of independent worker processes.
- `MAIN_RUN_DIR`: fixed output directory for resumable runs.
- `MAIN_ITERATIONS`, `MAIN_ALNS_ITERATIONS`, `MAIN_ALNS_ADA_ITERATIONS`,
  `MAIN_ALNS_Q_ITERATIONS`: fixed iteration budgets.
- `MAIN_ALNS_Q_ALPHA`, `MAIN_ALNS_Q_GAMMA`, `MAIN_ALNS_Q_TAU`: Q-selector
  hyperparameters.
- `MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS`: wall-clock budget per debris location;
  the main Experiment 3 protocol uses `5`.

After parameter tuning, update only these selected-parameter blocks in
`config.py`:

- `SELECTED_ALNS_COMMON_CONFIG`
- `SELECTED_ALNS_ADA_CONFIG`
- `SELECTED_ALNS_Q_CONFIG`

The paper runners read these blocks directly.

## Paper Experiment Protocol

The paper workflow compares operator-selection policies while holding the
dataset, objective, feasibility model, operator pool, and run budget fixed.

Parameter tuning:

```powershell
.\experiments\paper\run_exp1_common_tuning.ps1
.\experiments\paper\run_exp1_ada_rho_tuning.ps1
.\experiments\paper\run_exp1_q_tuning.ps1
```

Main time-budgeted evaluation:

```powershell
.\experiments\paper\run_exp3_time_budget_all.ps1
python scripts\summarize_exp3_time_budget.py
```

Linux entry point for the same time-budgeted runner:

```bash
python -u scripts/run_exp3_time_budget.py
```

Ablation and operator-behavior analyses:

```powershell
.\experiments\paper\run_exp4_ablation.ps1 -Variant full
python scripts\summarize_exp4_ablation.py
python scripts\summarize_exp4_operator_behavior.py
```

See `experiments/paper/README.md` for the full
protocol.

## Outputs

Each run creates a directory under `results/comparative_runs/` or
`results/paper_experiments/`.

Common output files:

- `all_runs.csv`: one row per completed run.
- `comparison_summary.csv`: per-dataset policy summary.
- `cost_history.csv`: sparse convergence trace when
  `MAIN_WRITE_HISTORY=true`.
- `operator_stats.csv`: aggregated operator/state/phase/mode statistics when
  `MAIN_WRITE_OPERATOR_STATS=true`.

Use `operator_stats.csv`, not sparse `cost_history.csv`, for operator-selection
frequency analysis.

## Reproducibility Notes

- Stable run seeds are generated from dataset, policy, run id, and
  `MAIN_BASE_SEED`.
- Resumable runs skip completed `(dataset, algorithm, run_id)` tuples already
  present in `all_runs.csv`.
- Absolute costs should be compared within the same instance only; use relative
  gaps or ranks for cross-instance summaries.
- Very small smoke-test budgets may produce infeasible solutions; this is
  expected and only validates integration.

## For Reviewers

This repository is intended to demonstrate:

- algorithm engineering for metaheuristics and reinforcement learning;
- reproducible experimental design;
- clean result logging and resumable experiment execution;
- regression testing around research code.
$env:MAIN_DATASETS='test/10_normal/marine_debris_10_normal_01.csv'
$env:MAIN_ALGORITHMS='ALNS,ALNS-Ada,ALNS-Q'
$env:MAIN_NUM_RUNS='1'
$env:MAIN_ITERATIONS='5'
$env:MAIN_RESULTS_ROOT='results/demo_smoke'

python main.py
