# Paper Experiment Protocol

This folder contains the reproducible entry points for the operator-selection study.
All documented scripts use `benchmark_marine_debris` and write generated outputs under
`results/paper_experiments`.

## Study Scope

The reported study compares three operator-selection policies inside the same ALNS
framework:

- `ALNS`: uniform random selection of destroy--repair actions.
- `ALNS-Ada`: adaptive roulette selection based on historical scores.
- `ALNS-Q`: state-aware Q-assisted selection.

The three policies use the same datasets, objective function, feasibility checks,
destroy--repair pool, seed budget, and wall-clock budget. Exploratory baselines such
as ACO, nearest-neighbor, and adapted external selectors are intentionally excluded
from the documented workflow.

Run the scripts sequentially by default. If PowerShell blocks local scripts,
enable them only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## Experiment 1: Parameter Tuning

Experiment 1 is split into three screening phases. Exp1-A tunes common ALNS
parameters with the neutral random-selection policy. Exp1-B tunes only the
adaptive reaction factor `rho`. Exp1-C tunes RL-specific parameters after the
shared settings have been frozen.

All Experiment-1 runners use one validation instance and 20 independent seeds
per configuration by default. Each run has a fixed budget of `20,000` search
iterations. This keeps parameter screening independent from machine speed.
Override the budget with `-Iterations` only for an explicitly separate
calibration study. Experiment-1 histories are sparse: they record only the first
iteration, final iteration, and iterations where the best feasible cost changes.
PowerShell progress output is reduced to the final iteration by default.

```powershell
.\experiments\paper\run_exp1_common_tuning.ps1
.\experiments\paper\run_exp1_ada_rho_tuning.ps1
.\experiments\paper\run_exp1_q_tuning.ps1
```

Experiment 1 can be parallelized safely at the independent-seed level. The
Exp1 PowerShell runners default to `-Workers 4`. Use `-Workers 1` for strict
sequential execution. Set `-RunName` to a fixed folder name when using
multiprocessing so that interrupted jobs can resume from the same `all_runs.csv`:

```powershell
.\experiments\paper\run_exp1_ada_rho_tuning.ps1 -Workers 4 -RunName server_run
.\experiments\paper\run_exp1_q_tuning.ps1 -Workers 4 -RunName server_run
```

Only the parent process writes result files. Completed `(dataset, policy, seed)`
tuples are skipped on rerun, and `all_runs.csv` is sorted after the job finishes.

The screening phases use `val/100_heterogeneous/marine_debris_100_heterogeneous_03.csv`.
After each phase, update
only the corresponding selected-parameter block in `config.py`:

- `SELECTED_ALNS_COMMON_CONFIG` after Exp1-A.
- `SELECTED_ALNS_ADA_CONFIG` after Exp1-B.
- `SELECTED_ALNS_Q_CONFIG` after Exp1-C and confirmation.

The PowerShell runners read these blocks automatically. Do not copy frozen values
manually into individual runner files.

The next stage confirms the shortlisted Q-specific settings on an independent calibration instance
that is not used by Experiment 3:

```powershell
.\experiments\paper\run_exp1_confirm.ps1
```

The default confirmation instance is:

```text
train/100_heterogeneous/marine_debris_100_heterogeneous_04.csv
```

Select the final setting using feasibility and normalized per-instance gaps. Do
not rank configurations by averaging absolute costs across different instances.

## Experiment 3: Time-Budgeted Solution Quality

Experiment 3 is the main evaluation of final solution quality under a common
wall-clock budget.

```powershell
.\experiments\paper\run_exp3_time_budget_all.ps1
```

The test set contains 36 instances: 6 sizes (`10`, `20`, `30`, `50`, `100`,
and `200`), 3 families, and 2 instances per family-size pair. Each policy is
executed with 10 independent seeds on each instance, yielding 1080 runs in
total. The default wall-clock budget is `5N` seconds for an instance with
`N` debris locations. Experiment-3 runners write final-result rows, sparse
convergence traces, and operator-selection statistics. Each
convergence trace records only the first iteration, final iteration, and
iterations where the best feasible cost changes. Operator behavior is analyzed
from `operator_stats.csv`, which aggregates all iterations by action, state,
phase, and selection mode.

The runner processes one instance at a time. For that instance it evaluates
`ALNS`, `ALNS-Ada`, and `ALNS-Q`, including all seeds, before moving to the next
instance. It appends every finished run to a stable `all_runs.csv`. If a server
job is interrupted, invoke the same command again to skip completed
instance-policy-seed tuples and resume the remaining work. On Linux, run:

```bash
python -u scripts/run_exp3_time_budget.py
```

Report cost statistics separately for each instance. Relative gaps and ranks may
be summarized across instances; absolute costs from different instances must not
be pooled into one mean.

The fixed-iteration runner is retained as a complementary analysis at `20,000`
iterations. It must be reported separately from the time-budgeted main results:

```powershell
.\experiments\paper\run_exp3_quality_all.ps1
```

Summarize the time-budgeted Experiment 3:

```powershell
python scripts\summarize_exp3_time_budget.py
```

## Experiment 4: Ablation and Operator Behavior

Run ablations after freezing the Experiment-1 configuration:

```powershell
.\experiments\paper\run_exp4_ablation.ps1 -Variant full
.\experiments\paper\run_exp4_ablation.ps1 -Variant no_q
.\experiments\paper\run_exp4_ablation.ps1 -Variant no_bridge
.\experiments\paper\run_exp4_ablation.ps1 -Variant no_neighbor
.\experiments\paper\run_exp4_ablation.ps1 -Variant no_compact_state
.\experiments\paper\run_exp4_ablation.ps1 -Variant no_pressure_state
```

Summarize the ablation results:

```powershell
python scripts\summarize_exp4_ablation.py
```

The operator-state analysis reuses completed Experiment-3 `ALNS-Q`
`operator_stats.csv` files:

```powershell
python scripts\summarize_exp4_operator_behavior.py
```

This analysis should not read sparse `cost_history.csv` files. It uses the
aggregated operator statistics so the reported selection frequencies reflect
all iterations without storing one trace row per iteration.

## Generic Summary

For a per-run inventory of generated experiments:

```powershell
python scripts\summarize_paper_experiments.py
```

