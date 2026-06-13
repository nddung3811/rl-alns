# RL-ALNS for Marine Debris Collection

**Tabular Q-learning-assisted large neighborhood search for constrained vessel routing.**

Research implementation of three ALNS variants with a shared synthetic benchmark, route-cost model and feasibility checks. The goal is to study search behavior under controlled experiment budgets.

[Quick start](#quick-start) · [Method and architecture](#method-and-architecture) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Paper runners](experiments/paper/README.md)

## What is implemented

| Variant | Operator-selection strategy |
| --- | --- |
| `ALNS` | Uniform random selection from the curated destroy–repair pool |
| `ALNS-Ada` | Adaptive roulette weights from historical operator scores |
| `ALNS-Q` | Online tabular Q-values with state-aware gating and search heuristics |

All variants evaluate vessel capacity, time windows and fuel feasibility using the same route evaluator. Costs include fuel, labor, used-vessel fixed costs and constraint penalties. The cost settings are synthetic and implementation-specific.

## Quick start

Validated with **Python 3.12**. Create and activate a virtual environment, then install the tested environment and run the suite:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
```

On macOS/Linux, activate with `source .venv/bin/activate`. `requirements.txt` records the supported dependency ranges; `requirements-lock.txt` records the environment used for this review.

Run a small local example with a one-second per-policy budget and a ten-iteration safety cap:

```bash
python scripts/run_exp3_time_budget.py --datasets test/10_normal/marine_debris_10_normal_01.csv --algorithms ALNS,ALNS-Ada,ALNS-Q --runs 1 --workers 1 --seconds-per-debris 0.1 --max-iterations 10 --skip-summary --output-dir results/demo_smoke
```

No external API, credentials or source-data download is needed. This is an integration smoke run, not evidence of one policy outperforming another.

| Policy | Feasible | Objective cost in the smoke run |
| --- | --- | ---: |
| ALNS | Yes | 2552.74 |
| ALNS-Ada | Yes | 2534.47 |
| ALNS-Q | Yes | 2585.18 |

Each policy has its own deterministic seed. All three reached the ten-iteration cap. Time limits are checked between iterations using a monotonic clock, so initialization or one long iteration can exceed a very small budget.

## Method and architecture

```mermaid
flowchart LR
    A[Synthetic CSV and distance matrix] --> B[Validated MarineDataset]
    B --> C[Shared route evaluation and operators]
    C --> D[Random ALNS]
    C --> E[Adaptive ALNS]
    C --> F[Q-assisted ALNS]
    D --> G[Run logs and feasibility reports]
    E --> G
    F --> G
```

The Q-assisted variant uses **27 discrete states** from stagnation, route compactness and constraint pressure, and **21 curated destroy–repair pairs**. It learns within each search run; the Q-table is reset for a new solve. The `train/` benchmark split is for parameter calibration, not offline pretraining of a transferable RL policy.

ALNS-Q also includes action biases, gates and other search mechanisms. Comparing the three variants does not isolate the effect of Q-values alone; the paper runners include matched ablations for mechanism analysis.

| Path | Responsibility |
| --- | --- |
| `src/algorithms/` | Shared ALNS base and random, adaptive and Q-assisted solvers |
| `src/operators/` | Destroy/repair neighborhoods and scale policies |
| `src/utils/` | Dataset validation, initialization, fitness and result writing |
| `src/core/` | Run identities, logging and experiment utilities |
| `main.py`, `config.py` | Batch orchestration and selected experiment settings |
| `scripts/`, `experiments/paper/` | Bounded runs, summaries, calibration and ablations |
| `tests/` | Routing, feasibility, input, checkpoint, timing and resume regression tests |

## Benchmark and experiment protocol

The repository includes **180 generated instances**: six sizes (10–200 debris points), three spatial families and ten instances per size/family. Each CSV has its matching numeric distance matrix.

| Split | Instance IDs per size/family | Count | Purpose |
| --- | --- | ---: | --- |
| `train/` | 04–10 | 126 | Parameter calibration |
| `val/` | 03 | 18 | Validation and configuration selection |
| `test/` | 01–02 | 36 | Final experiment reporting |

[Benchmark provenance](benchmark_marine_debris/README.md) · [Full reproduction protocol](docs/REPRODUCIBILITY.md)

Use the same instance, cost parameters, operator pool and budget when comparing policies. Report multiple independent runs; compare relative gaps/ranks across different instances. A smoke run or a best-observed solution is not an optimality certificate.

## Outputs and resume

Generated runs stay under ignored `results/`. `all_runs.csv` records completed runs; `cost_history.csv` is a sparse convergence trace; `operator_stats.csv` is the source for selection-frequency analysis.

Reusing an output directory skips completed `(dataset, algorithm, run_id)` tuples after checking seeds and time budgets. It does **not** restore an interrupted search iteration or certify unchanged source/data/configuration. Keep the same Git revision, inputs and settings when resuming; use a new output directory for protocol changes. See [the resume contract](docs/REPRODUCIBILITY.md#5-resuming-interrupted-jobs).

## Scope

This is a research solver with local CPU workflows. No production deployment, deep-RL policy or superiority claim is implied by the example. Historical paper/thesis results must be read with their own instance set and configuration. The supported entry points and reporting rules are documented in [Reproducibility](docs/REPRODUCIBILITY.md).

[Publication scope and checks](docs/PUBLICATION.md)


## Lightweight CI

[Offline checks](.github/workflows/offline-ci.yml) run on the standard Ubuntu runner
only while the repository is public. No deployments, API calls, model/data downloads,
research training or artifact uploads are part of this job. Dependencies are installed
before the tests. The workflow has read-only permissions, pinned actions and a timeout.
