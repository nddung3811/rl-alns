# Reproducibility Guide

This guide records the minimum steps needed to reproduce the experiment workflow
without relying on local IDE state.

## 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q
```

The codebase targets Python 3.10+.

## 2. Benchmark Inputs

Published experiment scripts use:

- `benchmark_marine_debris/datasets/`
- `benchmark_marine_debris/distance/`

Every dataset CSV needs a matching distance matrix in the distance directory.
The expected matrix filename format is:

```text
distance_matrix_<dataset_key>.npy
```

Regenerate the synthetic benchmark if needed:

```powershell
python scripts\generate_benchmark.py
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
