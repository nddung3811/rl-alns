"""Run Experiment 3 with a resumable wall-clock budget.

The main protocol evaluates datasets sequentially. For each dataset, it runs
the three operator-selection policies and their independent seeds before
moving to the next dataset. Results are appended after every completed run so
an interrupted server job can resume without repeating finished work.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ALGORITHMS = ("ALNS", "ALNS-Ada", "ALNS-Q")
DEFAULT_SIZES = (10, 20, 30, 50, 100, 200)
DEFAULT_FAMILIES = ("normal", "heterogeneous", "clustered_outliers")
SELECTED_PARAM_OVERRIDE_NAMES = (
    "MAIN_ALNS_COMMON_INITIAL_TEMPERATURE",
    "MAIN_ALNS_COMMON_COOLING_RATE",
    "MAIN_ALNS_COMMON_RESTART_STAGNATION",
    "MAIN_ALNS_COMMON_RESTART_TEMPERATURE_FLOOR",
    "MAIN_ALNS_COMMON_ELITE_SIZE",
    "MAIN_DESTROY_Q_MIN_ABS",
    "MAIN_DESTROY_Q_MAX_ABS",
    "MAIN_ALNS_ADA_RHO",
    "MAIN_ALNS_Q_ALPHA",
    "MAIN_ALNS_Q_GAMMA",
    "MAIN_ALNS_Q_TAU",
    "MAIN_ALNS_Q_TAU_MIN",
    "MAIN_ALNS_Q_TAU_DECAY",
    "MAIN_ALNS_Q_STAGNATION_BINS",
    "MAIN_ALNS_Q_SCHEDULE_ITERATIONS",
    "MAIN_ALNS_Q_NEIGHBOR_ENABLE_RATIO",
    "MAIN_ALNS_Q_NEIGHBOR_EARLY_PROBE_PROB",
)


def default_datasets() -> list[str]:
    return [
        f"test/{size}_{family}/marine_debris_{size}_{family}_{instance:02d}.csv"
        for size in DEFAULT_SIZES
        for family in DEFAULT_FAMILIES
        for instance in (1, 2)
    ]


def split_csv_arg(raw: str | None, default: tuple[str, ...] | list[str]) -> list[str]:
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_done_set(
    csv_path: Path,
    *,
    base_seed: int | None = None,
    seconds_per_debris: float | None = None,
) -> set[tuple[str, str, int]]:
    """Load completed dataset-policy-seed tuples from an existing result CSV."""
    if not csv_path.exists():
        return set()
    from src.core.utils import stabilize_seed

    done: set[tuple[str, str, int]] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as csvfile:
        for line_number, row in enumerate(csv.DictReader(csvfile), start=2):
            try:
                key = (row["dataset"], row["algorithm"], int(row["run_id"]))
                if base_seed is not None:
                    expected_seed = stabilize_seed(*key, base_seed=base_seed)
                    if int(row["run_seed"]) != expected_seed:
                        raise ValueError("run_seed differs from the requested protocol")
                if seconds_per_debris is not None:
                    expected_budget = seconds_per_debris * int(row["n_debris"])
                    actual_budget = float(row["time_limit_seconds"])
                    if not math.isfinite(actual_budget) or not math.isclose(
                        actual_budget, expected_budget, rel_tol=1e-9, abs_tol=5e-5
                    ):
                        raise ValueError("time budget differs from the requested protocol")
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    f"Cannot resume {csv_path}: incompatible or incomplete row {line_number}. "
                    "Use a separate --output-dir or --overwrite for a new protocol."
                ) from None
            done.add(key)
    return done


def configure_environment(args: argparse.Namespace) -> None:
    """Set protocol values before importing modules that read config at import time."""
    for name in SELECTED_PARAM_OVERRIDE_NAMES:
        os.environ.pop(name, None)
    os.environ["MAIN_DATA_FILE"] = "benchmark_marine_debris/datasets"
    os.environ["MAIN_DISTANCE_MATRIX_FILE"] = "benchmark_marine_debris/distance"
    os.environ["MAIN_ITERATIONS"] = str(args.max_iterations)
    os.environ["MAIN_ALNS_ITERATIONS"] = str(args.max_iterations)
    os.environ["MAIN_ALNS_ADA_ITERATIONS"] = str(args.max_iterations)
    os.environ["MAIN_ALNS_Q_ITERATIONS"] = str(args.max_iterations)
    os.environ["MAIN_TIME_LIMIT_PER_DEBRIS_SECONDS"] = str(args.seconds_per_debris)
    os.environ.pop("MAIN_TIME_LIMIT_SECONDS", None)
    os.environ["MAIN_BASE_SEED"] = str(args.base_seed)
    os.environ.setdefault("MAIN_WRITE_HISTORY", "true")
    os.environ.setdefault("MAIN_WRITE_OPERATOR_STATS", "true")
    os.environ.setdefault("MAIN_PROGRESS_LOG_EVERY", str(args.max_iterations))
    os.environ.setdefault("MAIN_PRINT_ALNS_Q_CONFIG", "false")
    os.environ["MAIN_WORKERS"] = "1"


def solve_task(task: tuple[str, str, int]) -> dict:
    """Solve one dataset-policy-seed task in a worker process."""
    dataset_name, algorithm_name, run_id = task
    from main import solve_once
    from src.utils.data_loader import MarineDataset

    dataset = MarineDataset(dataset_name)
    return solve_once(dataset_name, dataset, algorithm_name, run_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20, help="independent seeds per policy-instance pair")
    parser.add_argument("--seconds-per-debris", type=float, default=5.0, help="wall-clock budget multiplier")
    parser.add_argument("--max-iterations", type=int, default=100_000_000, help="safety iteration cap")
    parser.add_argument("--base-seed", type=int, default=20_450_806)
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes for independent runs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/paper_experiments/exp3_time_budget"),
    )
    parser.add_argument("--algorithms", help="comma-separated subset for diagnostics")
    parser.add_argument("--datasets", help="comma-separated subset for diagnostics")
    parser.add_argument("--overwrite", action="store_true", help="replace the stable all_runs.csv before running")
    parser.add_argument("--dry-run", action="store_true", help="print the protocol without solving instances")
    parser.add_argument("--skip-summary", action="store_true", help="do not generate summary tables and convergence plots after solving")
    args = parser.parse_args()
    if args.runs <= 0:
        parser.error("--runs must be positive")
    if not math.isfinite(args.seconds_per_debris) or args.seconds_per_debris <= 0:
        parser.error("--seconds-per-debris must be positive and finite")
    if args.max_iterations <= 0:
        parser.error("--max-iterations must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    return args


def main() -> None:
    args = parse_args()
    algorithms = split_csv_arg(args.algorithms, DEFAULT_ALGORITHMS)
    unknown = sorted(set(algorithms) - set(DEFAULT_ALGORITHMS))
    if unknown:
        raise ValueError(f"Unsupported algorithms: {', '.join(unknown)}")
    datasets = split_csv_arg(args.datasets, default_datasets())
    total = len(datasets) * len(algorithms) * args.runs

    print("Experiment 3 - Resumable Time-Budgeted Operator-Selection Study")
    print(f"datasets={len(datasets)} | algorithms={','.join(algorithms)} | runs={args.runs} | workers={args.workers}")
    print(f"budget={args.seconds_per_debris:g} * N seconds | max_iterations={args.max_iterations}")
    print(f"output={args.output_dir}")
    print("order=dataset -> algorithm -> run")
    if args.dry_run:
        print(f"Dry-run only: planned_runs={total}")
        return

    configure_environment(args)
    from main import solve_once, write_history, write_operator_stats, write_run_row
    from src.core.utils import initialize_csv_file
    from src.utils.data_loader import MarineDataset

    all_runs_csv = args.output_dir / "all_runs.csv"
    if args.overwrite or not all_runs_csv.exists():
        initialize_csv_file(all_runs_csv)
    done_set = set() if args.overwrite else load_done_set(
        all_runs_csv,
        base_seed=args.base_seed,
        seconds_per_debris=args.seconds_per_debris,
    )
    target_keys = {
        (dataset_name, algorithm_name, run_id)
        for dataset_name in datasets
        for algorithm_name in algorithms
        for run_id in range(1, args.runs + 1)
    }
    completed = len(target_keys & done_set)
    print(f"resume={completed}/{total} target runs already completed")

    for dataset_name in datasets:
        pending = any(
            (dataset_name, algorithm_name, run_id) not in done_set
            for algorithm_name in algorithms
            for run_id in range(1, args.runs + 1)
        )
        if not pending:
            print(f"\nDataset: {dataset_name} | already complete")
            continue
        dataset = MarineDataset(dataset_name)
        print(f"\nDataset: {dataset_name} | debris={dataset.n_debris} | fleet={len(dataset.fleets)}")
        tasks = [
            (dataset_name, algorithm_name, run_id)
            for algorithm_name in algorithms
            for run_id in range(1, args.runs + 1)
            if (dataset_name, algorithm_name, run_id) not in done_set
        ]
        if args.workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                future_by_task = {task: executor.submit(solve_task, task) for task in tasks}
                for task in tasks:
                    completed += 1
                    dataset_key, algorithm_name, run_id = task
                    print(f"  [{completed}/{total}] {algorithm_name} run {run_id}/{args.runs}")
                    future = future_by_task[task]
                    run_data = future.result()
                    write_run_row(all_runs_csv, run_data)
                    write_history(args.output_dir, run_data)
                    write_operator_stats(args.output_dir, run_data)
                    done_set.add(task)
            continue
        for algorithm_name in algorithms:
            for run_id in range(1, args.runs + 1):
                key = (dataset_name, algorithm_name, run_id)
                if key in done_set:
                    continue
                completed += 1
                print(f"  [{completed}/{total}] {algorithm_name} run {run_id}/{args.runs}")
                run_data = solve_once(dataset_name, dataset, algorithm_name, run_id)
                write_run_row(all_runs_csv, run_data)
                write_history(args.output_dir, run_data)
                write_operator_stats(args.output_dir, run_data)
                done_set.add(key)

    print(f"\nWrote resumable runs: {all_runs_csv}")
    if args.skip_summary:
        print("Summary generation skipped.")
    else:
        summary_cmd = [
            sys.executable,
            "scripts/summarize_exp3_time_budget.py",
            "--root",
            str(args.output_dir),
        ]
        print("Generating summary tables and convergence plots...")
        subprocess.run(summary_cmd, check=True)


if __name__ == "__main__":
    main()
