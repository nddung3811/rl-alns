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
destroy--repair pool, seed budget, and iteration budget. Exploratory baselines such
as ACO, nearest-neighbor, and adapted external selectors are intentionally excluded
from the documented workflow.

Run the scripts sequentially in one terminal. If PowerShell blocks local scripts,
enable them only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## Experiment 1: Parameter Tuning

Stage 1 screens RL-specific parameters on the three validation instances:

```powershell
.\experiments\paper\run_exp1_tuning.ps1
```

Stage 2 confirms the shortlisted settings on an independent calibration instance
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

## Experiment 3: Time-Budgeted Solution Quality and Convergence

Experiment 3 is the main evaluation. It includes both final solution quality and
convergence histories, so a separate convergence experiment is not required.

```powershell
.\experiments\paper\run_exp3_time_budget_all.ps1
```

The test set contains 36 instances: 6 sizes (`10`, `20`, `30`, `50`, `100`,
and `200`), 3 families, and 2 instances per family-size pair. Each policy is
executed with 10 independent seeds on each instance, yielding 1080 runs in
total. The default wall-clock budget is `10N` seconds for an instance with
`N` debris locations. Every run still writes its final solution and
time-indexed convergence history.

Report cost statistics separately for each instance. Relative gaps and ranks may
be summarized across instances; absolute costs from different instances must not
be pooled into one mean.

The fixed-iteration runner is retained only for complementary or archival runs:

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

The operator-state analysis reuses completed Experiment-3 `ALNS-Q` histories:

```powershell
python scripts\summarize_exp4_operator_behavior.py
```

## Generic Summary

For a per-run inventory of generated experiments:

```powershell
python scripts\summarize_paper_experiments.py
```

