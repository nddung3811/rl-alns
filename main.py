"""Sequential experiment runner for the three public ALNS operator selectors."""

from __future__ import annotations

import csv
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")

import config
from src.algorithms import ALNS, ALNS_ada
from src.algorithms.rl.q_assisted import ALNS_Q
from src.core.utils import (
    build_run_summary,
    create_run_output_dir,
    dataset_sort_key,
    initialize_csv_file,
    slugify,
    stabilize_seed,
)
from src.utils.data_loader import MarineDataset
from src.utils.result_writer import (
    write_comparison_summary_csv,
    write_result_to_csv,
)


ALGORITHM_SPECS = {
    "ALNS": {"slug": "alns", "class": ALNS},
    "ALNS-Ada": {"slug": "alns_ada", "class": ALNS_ada},
    "ALNS-Q": {"slug": "alns_q", "class": ALNS_Q},
}
DEFAULT_ALGORITHMS = ("ALNS", "ALNS-Ada", "ALNS-Q")
DEFAULT_DATASETS = (
    "val/50_clustered_outliers/marine_debris_50_clustered_outliers_03.csv",
    "test/50_clustered_outliers/marine_debris_50_clustered_outliers_01.csv",
    "test/50_clustered_outliers/marine_debris_50_clustered_outliers_02.csv",
)


def get_algorithms() -> list[str]:
    raw = os.getenv("MAIN_ALGORITHMS", "").strip()
    algorithms = [item.strip() for item in raw.split(",") if item.strip()]
    algorithms = algorithms or list(DEFAULT_ALGORITHMS)
    unknown = sorted(set(algorithms) - set(ALGORITHM_SPECS))
    if unknown:
        raise ValueError(f"Unsupported algorithms: {', '.join(unknown)}")
    return algorithms


def get_datasets() -> list[str]:
    raw = os.getenv("MAIN_DATASETS", "").strip()
    datasets = [item.strip() for item in raw.split(",") if item.strip()]
    return sorted(datasets or list(DEFAULT_DATASETS), key=dataset_sort_key)


def get_iterations(algorithm_name: str) -> int:
    env_names = ["MAIN_ITERATIONS"]
    if algorithm_name == "ALNS":
        env_names = ["MAIN_ALNS_ITERATIONS", *env_names]
    elif algorithm_name == "ALNS-Ada":
        env_names = ["MAIN_ALNS_ADA_ITERATIONS", "MAIN_ALNS_ITERATIONS", *env_names]
    else:
        env_names = ["MAIN_ALNS_Q_ITERATIONS", *env_names]
    for env_name in env_names:
        raw = os.getenv(env_name, "").strip()
        if raw:
            return int(raw)
    return 20000


def get_num_runs() -> int:
    return int(os.getenv("MAIN_NUM_RUNS", "5"))


def solve_once(dataset_name: str, dataset: Any, algorithm_name: str, run_id: int) -> dict[str, Any]:
    seed = stabilize_seed(dataset_name, algorithm_name, run_id)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

    algorithm_class = ALGORITHM_SPECS[algorithm_name]["class"]
    result = algorithm_class(dataset).solve(iterations=get_iterations(algorithm_name))
    result["algorithm_name"] = algorithm_name
    summary = build_run_summary(dataset_name, dataset, result)
    return {
        "dataset_name": dataset_name,
        "algorithm": algorithm_name,
        "run_id": run_id,
        "seed": seed,
        "result": result,
        "summary": summary,
    }


def write_run_row(csv_path: Path, run_data: dict[str, Any]) -> None:
    result = run_data["result"]
    write_result_to_csv(
        dataset_name=run_data["dataset_name"],
        algorithm_name=run_data["algorithm"],
        initial_solution=[],
        final_solution=[],
        initial_cost=result["initial_cost"],
        final_cost=result["final_cost"],
        execution_time=result["execution_time"],
        final_routes=result.get("final_routes") or [],
        summary=run_data["summary"],
        output_file=str(csv_path),
        run_id=run_data["run_id"],
        run_seed=run_data["seed"],
        aggregate_tag="run",
        time_limit_seconds=result.get("time_limit_seconds"),
        completed_iterations=result.get("completed_iterations"),
        stopping_reason=result.get("stopping_reason", ""),
    )


def write_history_enabled() -> bool:
    raw = os.getenv("MAIN_WRITE_HISTORY", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def write_history(run_dir: Path, run_data: dict[str, Any]) -> None:
    if not write_history_enabled():
        return
    history = run_data["result"].get("cost_history") or []
    if not history:
        return
    spec = ALGORITHM_SPECS[run_data["algorithm"]]
    dataset_slug = slugify(run_data["dataset_name"])
    output_dir = (
        run_dir
        / spec["slug"]
        / "per_run"
        / dataset_slug
        / f"seed_{run_data['run_id']:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cost_history.csv"
    fieldnames: list[str] = []
    for row in history:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def write_operator_stats_enabled() -> bool:
    raw = os.getenv("MAIN_WRITE_OPERATOR_STATS", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def write_operator_stats(run_dir: Path, run_data: dict[str, Any]) -> None:
    if not write_operator_stats_enabled():
        return
    rows = run_data["result"].get("operator_stats") or []
    if not rows:
        return
    spec = ALGORITHM_SPECS[run_data["algorithm"]]
    dataset_slug = slugify(run_data["dataset_name"])
    output_dir = (
        run_dir
        / spec["slug"]
        / "per_run"
        / dataset_slug
        / f"seed_{run_data['run_id']:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "operator_stats.csv"
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_dataset_runs(dataset_name: str, algorithm_name: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    feasible = [
        item for item in runs
        if item["summary"]["feasible"] and math.isfinite(item["result"]["final_cost"])
    ]
    selected = feasible or runs
    best = min(selected, key=lambda item: item["result"]["final_cost"])
    costs = [item["result"]["final_cost"] for item in feasible]
    times = [item["result"]["execution_time"] for item in runs]
    return {
        "scope": "dataset",
        "dataset": dataset_name,
        "algorithm": algorithm_name,
        "runs": len(runs),
        "feasible_runs": len(feasible),
        "best_cost": best["result"]["final_cost"],
        "mean_cost": sum(costs) / len(costs) if costs else math.inf,
        "best_execution_time": best["result"]["execution_time"],
        "mean_execution_time": sum(times) / len(times),
        "mean_avg_capacity_util_pct": _mean_summary(runs, "avg_capacity_util_pct"),
        "mean_total_tw_violation_h": _mean_summary(runs, "total_tw_violation_h"),
        "mean_total_capacity_violation": _mean_summary(runs, "total_capacity_violation"),
        "mean_total_fuel_violation": _mean_summary(runs, "total_fuel_violation"),
    }


def _mean_summary(runs: list[dict[str, Any]], field: str) -> float:
    values = [float(item["summary"].get(field, 0.0)) for item in runs]
    return sum(values) / len(values) if values else 0.0


def print_dataset_summary(dataset_name: str, rows: list[dict[str, Any]]) -> None:
    print(f"\nSummary: {dataset_name}")
    print(f"{'Algorithm':<12}{'Best cost':>14}{'Mean cost':>14}{'Mean time':>14}{'Feasible':>12}")
    for row in rows:
        print(
            f"{row['algorithm']:<12}"
            f"{row['best_cost']:>14.2f}"
            f"{row['mean_cost']:>14.2f}"
            f"{row['mean_execution_time']:>14.2f}"
            f"{row['feasible_runs']:>6}/{row['runs']:<5}"
        )


def main() -> None:
    algorithms = get_algorithms()
    datasets = get_datasets()
    num_runs = get_num_runs()
    run_dir = create_run_output_dir(os.getenv("MAIN_RESULTS_ROOT", "results/comparative_runs"))
    all_runs_csv = initialize_csv_file(run_dir / "all_runs.csv")
    summary_csv = run_dir / "comparison_summary.csv"
    summary_rows = []

    print("Marine Debris Collection - Sequential Operator-Selection Study")
    print(f"datasets={len(datasets)} | algorithms={','.join(algorithms)} | runs={num_runs}")
    print(f"output={run_dir}")

    for dataset_name in datasets:
        dataset_path = Path(config.DATA_FILE) / dataset_name
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        dataset = MarineDataset(dataset_name)
        print(f"\nDataset: {dataset_name} | debris={dataset.n_debris} | fleet={len(dataset.fleets)}")
        dataset_rows = []
        for algorithm_name in algorithms:
            algorithm_runs = []
            for run_id in range(1, num_runs + 1):
                print(f"  {algorithm_name} run {run_id}/{num_runs}")
                run_data = solve_once(dataset_name, dataset, algorithm_name, run_id)
                write_run_row(all_runs_csv, run_data)
                write_history(run_dir, run_data)
                write_operator_stats(run_dir, run_data)
                result = run_data["result"]
                summary = run_data["summary"]
                print(
                    "    result: "
                    f"best={result['final_cost']:.2f} | "
                    f"feasible={summary['feasible']} | "
                    f"iters={result.get('completed_iterations', '')} | "
                    f"time={result['execution_time']:.2f}s"
                )
                algorithm_runs.append(run_data)
            row = summarize_dataset_runs(dataset_name, algorithm_name, algorithm_runs)
            dataset_rows.append(row)
            summary_rows.append(row)
        print_dataset_summary(dataset_name, dataset_rows)

    write_comparison_summary_csv(str(summary_csv), summary_rows)
    print(f"\nWrote runs: {all_runs_csv}")
    print(f"Wrote per-dataset summary: {summary_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise


