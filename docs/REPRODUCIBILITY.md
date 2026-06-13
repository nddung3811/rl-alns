# Reproducibility Guide

This guide records the minimum steps needed to reproduce the experiment workflow
without relying on local IDE state.

## 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
```

The review environment was CPython 3.12.10 on Windows. The pinned environment is
recorded in `requirements-lock.txt`; `requirements.txt` retains dependency ranges.
Other Python/platform combinations have not been validated in this review.

## 2. Benchmark Inputs

Published experiment scripts use:

- `benchmark_marine_debris/datasets/`
- `benchmark_marine_debris/distance/`

Every dataset CSV needs a matching distance matrix in the distance directory.
The expected matrix filename format is:

```text
distance_matrix_<dataset_key>.npy
```

Regenerate into a separate ignored directory to preserve the canonical inputs
(the default generator seed is `20260525`):

```powershell
python scripts\generate_benchmark.py --root results/regenerated_benchmark
```

## 3. Seed Control

The main runner builds a stable seed from:

- `MAIN_BASE_SEED`
- dataset name
- algorithm name
- run id

Python `random` and NumPy are seeded before each algorithm run. This keeps
independent policy-instance-seed tuples reproducible and safe to resume.

## 4. Main Experiments

Run parameter tuning first:

```powershell
.\experiments\paper\run_exp1_common_tuning.ps1
.\experiments\paper\run_exp1_ada_rho_tuning.ps1
.\experiments\paper\run_exp1_q_tuning.ps1
```

After each phase, update only the selected configuration block in `config.py`:

- `SELECTED_ALNS_COMMON_CONFIG`
- `SELECTED_ALNS_ADA_CONFIG`
- `SELECTED_ALNS_Q_CONFIG`

Then run the time-budgeted main evaluation:

```powershell
.\experiments\paper\run_exp3_time_budget_all.ps1
python scripts\summarize_exp3_time_budget.py
```

On Linux:

```bash
python -u scripts/run_exp3_time_budget.py
```

## 5. Resuming Interrupted Jobs

Set a stable output directory with `MAIN_RUN_DIR` or the PowerShell runner
`-RunName` argument. When rerun, completed `(dataset, algorithm, run_id)` tuples
already present in `all_runs.csv` are skipped.

The runner checks saved seeds and time budgets against the requested protocol
before skipping any work. Incompatible or incomplete rows stop the resume so
results from different experiments cannot silently be combined. Use a separate
output directory for a changed protocol. The resume check does not establish
that source code, dataset contents or the iteration cap stayed identical, so
retain the Git revision and benchmark version alongside each experiment.

Example:

```powershell
.\experiments\paper\run_exp1_q_tuning.ps1 -Workers 4 -RunName server_run
```

## 6. Reporting Rules

- Compare absolute costs only within the same instance.
- Use relative gaps or ranks for summaries across heterogeneous instances.
- Use `operator_stats.csv` for operator frequency analysis.
- Do not use sparse `cost_history.csv` to infer full iteration-level selection
  frequencies.

## 7. Input and runtime contracts

The loader requires a depot plus at least one debris row, finite numeric latitude,
longitude, weight and service time, nonnegative weights/service times, and finite
ordered time windows. Coordinates must be in geographic bounds. A matrix must
be real, finite, nonnegative, square with the expected row count, and have a zero
diagonal. Directed/asymmetric matrices are supported. NumPy inputs are loaded
with pickle disabled.

Budgets use `time.perf_counter()` and are checked between iterations. A finite
nonpositive explicit budget disables the cap; NaN and infinity are rejected.
Initialization or a long iteration can overrun a very small budget.

The Q-selector checkpoint utility accepts finite real Q-values with the expected
shape and an optional finite positive temperature. It validates all fields before
changing either value; malformed fields cannot partially overwrite the state.
This utility is not an in-progress experiment resume mechanism.

## 8. Interpreting the method

The Q-table learns online and resets for each solve. The `train/` split calibrates
parameters; it does not train a transferable offline policy. ALNS-Q combines
Q-values with gates, biases and search heuristics. Main-variant comparisons do
not identify the isolated causal contribution of Q-learning; use matched
ablations and multiple runs before making that claim.
