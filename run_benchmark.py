"""
Standalone benchmark runner -- Paper-style online RL evaluation.

Methodology (follows the paper exactly):
  - No offline train/test split.
  - Each algorithm runs independently on each instance.
  - RL variants (ALNS-Q, ALNS-Q-Lite) learn ONLINE during the run
    (Q-table starts fresh per instance, learns while solving).
  - Each instance is run N times (seeds) for statistical robustness.
  - Results: RPD (Relative Percentage Deviation), mean cost, CPU time.

Usage:
  python run_benchmark.py                                   # defaults
  python run_benchmark.py --instances 5 --seeds 5
  python run_benchmark.py --size 50 --dist heterogeneous
  python run_benchmark.py --iterations 5000
  python run_benchmark.py --algorithms ALNS,ALNS-Q-Lite
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import config
from src.utils.data_loader import MarineDataset

# Algorithm imports
from src.algorithms.classic import ALNS
from src.algorithms.adaptive import ALNS_ada
from src.algorithms.q_learning import ALNS_Q
from src.algorithms.q_lite import ALNS_Q_Lite
from src.algorithms.q_online_paper import ALNS_Q_OnlinePaper


# =============================================================================
# Dataclasses
# =============================================================================
@dataclass
class RunResult:
    algorithm: str
    dataset: str
    seed: int
    best_cost: float
    execution_time: float
    iterations: int
    feasible: bool


@dataclass
class InstanceSummary:
    dataset: str
    algorithm: str
    costs: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)

    @property
    def mean_cost(self) -> float:
        valid = [c for c in self.costs if math.isfinite(c)]
        return sum(valid) / len(valid) if valid else float("inf")

    @property
    def best_cost(self) -> float:
        valid = [c for c in self.costs if math.isfinite(c)]
        return min(valid) if valid else float("inf")

    @property
    def mean_time(self) -> float:
        return sum(self.times) / len(self.times) if self.times else 0.0

    @property
    def n_feasible(self) -> int:
        return sum(1 for c in self.costs if math.isfinite(c))


# =============================================================================
# Algorithm registry
# =============================================================================
ALGORITHM_REGISTRY = {
    "ALNS": {
        "class": ALNS,
        "type": "classic",
        "description": "Baseline ALNS (random operator selection)",
    },
    "ALNS-Ada": {
        "class": ALNS_ada,
        "type": "classic",
        "description": "Adaptive ALNS (roulette wheel selection)",
    },
    "ALNS-Q": {
        "class": ALNS_Q,
        "type": "rl",
        "description": "ALNS + Q-Learning (18-state, 3 strengths)",
    },
    "ALNS-Q-Lite": {
        "class": ALNS_Q_Lite,
        "type": "rl",
        "description": "ALNS + Q-Learning Lite (6-state, online)",
    },
    "ALNS-Q-OnlinePaper": {
        "class": ALNS_Q_OnlinePaper,
        "type": "rl",
        "description": "Online Paper Style Q-ALNS",
    },
}


# =============================================================================
# Dataset discovery
# =============================================================================
def discover_datasets(
    data_dir: str = "data",
    size: int | None = None,
    dist: str | None = None,
    max_instances: int | None = None,
) -> list[str]:
    """Find CSV datasets matching optional size/distribution filters."""
    all_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))

    if size is not None:
        all_files = [f for f in all_files if f"_{size}_" in f]

    if dist is not None:
        all_files = [f for f in all_files if dist.lower() in f.lower()]

    if max_instances is not None:
        all_files = all_files[:max_instances]

    return all_files


# =============================================================================
# Single run executors
# =============================================================================
def _set_seed(seed_value: int) -> None:
    random.seed(seed_value)
    np.random.seed(seed_value % (2**32 - 1))


def run_classic(
    dataset: MarineDataset,
    algo_class: type,
    iterations: int,
) -> dict[str, Any]:
    """Run a classic (non-RL) ALNS variant."""
    algo = algo_class(dataset)
    return algo.solve(iterations=iterations)


def run_rl_online(
    dataset: MarineDataset,
    algo_class: type,
    iterations: int,
) -> dict[str, Any]:
    """Run an RL ALNS variant with FRESH Q-table (online learning from scratch)."""
    algo = algo_class(dataset=dataset, selector=None, episode=1)
    return algo.solve(iterations=iterations, learn=True)


# =============================================================================
# Main benchmark loop
# =============================================================================
def run_benchmark(
    datasets: list[str],
    algorithms: list[str],
    n_seeds: int = 3,
    iterations: int | None = None,
    base_seed: int = 20260404,
    output_dir: str = "results/benchmark",
) -> list[RunResult]:
    """Execute the full benchmark: algorithms x datasets x seeds."""

    os.makedirs(output_dir, exist_ok=True)
    results: list[RunResult] = []
    total_runs = len(datasets) * len(algorithms) * n_seeds
    run_counter = 0

    print("=" * 72)
    print("  ALNS-Q ONLINE BENCHMARK (Paper-Style)")
    print("=" * 72)
    print(f"  Datasets:    {len(datasets)}")
    print(f"  Algorithms:  {', '.join(algorithms)}")
    print(f"  Seeds/inst:  {n_seeds}")
    print(f"  Total runs:  {total_runs}")
    print("=" * 72)
    print()

    for ds_idx, ds_name in enumerate(datasets, 1):
        print(f"\n{'-' * 60}")
        print(f"  Dataset [{ds_idx}/{len(datasets)}]: {ds_name}")
        print(f"{'-' * 60}")

        dataset = MarineDataset(ds_name)
        n_debris = dataset.n_debris
        n_vessels = len(dataset.fleets)
        print(f"  Debris: {n_debris} | Vessels: {n_vessels}")

        # Determine iterations
        if iterations is not None:
            iters = iterations
        else:
            iters = config.ALNS_Q_CONFIG["iterations"]

        for algo_name in algorithms:
            spec = ALGORITHM_REGISTRY[algo_name]
            algo_class = spec["class"]
            algo_type = spec["type"]

            algo_costs = []
            algo_times = []

            print(f"\n  > {algo_name} ({spec['description']})")

            for seed_idx in range(1, n_seeds + 1):
                run_counter += 1
                combined_seed = base_seed + seed_idx * 1009
                _set_seed(combined_seed)

                t_start = time.time()

                try:
                    if algo_type == "classic":
                        result = run_classic(dataset, algo_class, iters)
                    else:
                        result = run_rl_online(dataset, algo_class, iters)

                    best_cost = result["final_cost"]
                    feasible = math.isfinite(best_cost)
                    exec_time = result["execution_time"]

                except Exception as e:
                    print(f"    [X] Seed {seed_idx}: ERROR - {e}")
                    best_cost = float("inf")
                    feasible = False
                    exec_time = time.time() - t_start

                algo_costs.append(best_cost)
                algo_times.append(exec_time)

                status = f"{best_cost:.2f}" if feasible else "INFEASIBLE"
                print(
                    f"    [{run_counter:3d}/{total_runs}] "
                    f"seed={seed_idx} | cost={status} | "
                    f"time={exec_time:.1f}s"
                )

                results.append(RunResult(
                    algorithm=algo_name,
                    dataset=ds_name,
                    seed=seed_idx,
                    best_cost=best_cost,
                    execution_time=exec_time,
                    iterations=iters,
                    feasible=feasible,
                ))

            # Per-algorithm summary for this dataset
            valid_costs = [c for c in algo_costs if math.isfinite(c)]
            if valid_costs:
                mean_c = sum(valid_costs) / len(valid_costs)
                best_c = min(valid_costs)
                mean_t = sum(algo_times) / len(algo_times)
                print(
                    f"    -- mean={mean_c:.2f} | best={best_c:.2f} | "
                    f"feasible={len(valid_costs)}/{n_seeds} | "
                    f"avg_time={mean_t:.1f}s"
                )
            else:
                print(f"    -- NO FEASIBLE SOLUTIONS")

    return results


# =============================================================================
# Post-processing: RPD computation & summary table
# =============================================================================
def compute_rpd_table(
    results: list[RunResult],
    algorithms: list[str],
) -> tuple[list[dict], dict[str, float]]:
    """
    Compute RPD (Relative Percentage Deviation) per algorithm per instance.

    RPD = (cost - best_known) / best_known x 100

    where best_known = best cost across ALL algorithms for that instance.
    """
    # Group by dataset
    by_dataset: dict[str, dict[str, InstanceSummary]] = {}
    for r in results:
        if r.dataset not in by_dataset:
            by_dataset[r.dataset] = {}
        if r.algorithm not in by_dataset[r.dataset]:
            by_dataset[r.dataset][r.algorithm] = InstanceSummary(
                dataset=r.dataset, algorithm=r.algorithm
            )
        summary = by_dataset[r.dataset][r.algorithm]
        summary.costs.append(r.best_cost)
        summary.times.append(r.execution_time)

    # Compute RPD for each (dataset, algorithm)
    rows = []
    algo_rpds: dict[str, list[float]] = {a: [] for a in algorithms}
    algo_times: dict[str, list[float]] = {a: [] for a in algorithms}

    for ds_name in sorted(by_dataset.keys()):
        ds_data = by_dataset[ds_name]

        # Best known cost across all algorithms for this instance
        best_known = float("inf")
        for algo_name in algorithms:
            if algo_name in ds_data:
                best_known = min(best_known, ds_data[algo_name].best_cost)

        row = {"dataset": ds_name, "best_known": best_known}
        for algo_name in algorithms:
            if algo_name in ds_data:
                s = ds_data[algo_name]
                mean_cost = s.mean_cost
                if math.isfinite(mean_cost) and math.isfinite(best_known) and best_known > 0:
                    rpd = ((mean_cost - best_known) / best_known) * 100.0
                else:
                    rpd = float("inf")
                row[f"{algo_name}_mean"] = mean_cost
                row[f"{algo_name}_best"] = s.best_cost
                row[f"{algo_name}_rpd"] = rpd
                row[f"{algo_name}_time"] = s.mean_time
                row[f"{algo_name}_feasible"] = f"{s.n_feasible}/{len(s.costs)}"

                if math.isfinite(rpd):
                    algo_rpds[algo_name].append(rpd)
                algo_times[algo_name].append(s.mean_time)
            else:
                row[f"{algo_name}_mean"] = float("inf")
                row[f"{algo_name}_rpd"] = float("inf")
                row[f"{algo_name}_time"] = 0.0
                row[f"{algo_name}_feasible"] = "0/0"
        rows.append(row)

    # Overall mean RPD per algorithm
    overall_rpd = {}
    for algo_name in algorithms:
        rpds = algo_rpds[algo_name]
        if rpds:
            overall_rpd[algo_name] = sum(rpds) / len(rpds)
        else:
            overall_rpd[algo_name] = float("inf")

    return rows, overall_rpd


def print_summary_table(
    rows: list[dict],
    algorithms: list[str],
    overall_rpd: dict[str, float],
) -> None:
    """Print a summary comparison table."""

    print("\n" + "=" * 100)
    print("  BENCHMARK RESULTS -- RPD Comparison")
    print("=" * 100)

    # Header
    col_w = 14
    header = f"{'Dataset':<42}"
    for algo in algorithms:
        short = algo.replace("ALNS-", "").replace("ALNS", "Base")
        header += f"{'RPD%':>{col_w}}"
    print(header)

    sub_header = f"{'':42}"
    for algo in algorithms:
        short = algo.replace("ALNS-", "").replace("ALNS", "Base")
        sub_header += f"{short:>{col_w}}"
    print(sub_header)
    print("-" * (42 + col_w * len(algorithms)))

    # Rows
    for row in rows:
        ds_short = row["dataset"].replace("marine_debris_", "").replace(".csv", "")
        line = f"  {ds_short:<40}"
        rpd_values = []
        for algo in algorithms:
            rpd = row.get(f"{algo}_rpd", float("inf"))
            rpd_values.append(rpd)

        best_rpd = min(rpd_values) if rpd_values else float("inf")
        for algo, rpd in zip(algorithms, rpd_values):
            if math.isfinite(rpd):
                marker = " *" if rpd <= best_rpd + 0.001 else "  "
                line += f"{rpd:>{col_w - 2}.2f}{marker}"
            else:
                line += f"{'N/A':>{col_w}}"
        print(line)

    # Footer -- overall mean RPD
    print("-" * (42 + col_w * len(algorithms)))
    footer = f"  {'MEAN RPD':<40}"
    best_overall = min(overall_rpd.values()) if overall_rpd else float("inf")
    for algo in algorithms:
        rpd = overall_rpd.get(algo, float("inf"))
        if math.isfinite(rpd):
            marker = " *" if rpd <= best_overall + 0.001 else "  "
            footer += f"{rpd:>{col_w - 2}.2f}{marker}"
        else:
            footer += f"{'N/A':>{col_w}}"
    print(footer)
    print("=" * 100)
    print("  * = best (lowest RPD) for that row")
    print()

    # Detailed cost table
    print("\n" + "=" * 100)
    print("  DETAILED COSTS & TIMES")
    print("=" * 100)

    col_w2 = 20
    header2 = f"{'Dataset':<32}"
    for algo in algorithms:
        short = algo.replace("ALNS-", "").replace("ALNS", "Base")
        header2 += f"{short + ' (cost/time)':>{col_w2}}"
    print(header2)
    print("-" * (32 + col_w2 * len(algorithms)))

    for row in rows:
        ds_short = row["dataset"].replace("marine_debris_", "").replace(".csv", "")
        line = f"  {ds_short:<30}"
        for algo in algorithms:
            mean = row.get(f"{algo}_mean", float("inf"))
            t = row.get(f"{algo}_time", 0.0)
            if math.isfinite(mean):
                line += f"{mean:>{col_w2 - 8}.1f} /{t:>5.0f}s "
            else:
                line += f"{'N/A':>{col_w2}}"
        print(line)
    print("=" * 100)


def save_results_csv(
    results: list[RunResult],
    rows: list[dict],
    algorithms: list[str],
    overall_rpd: dict[str, float],
    output_dir: str,
) -> None:
    """Save all results to CSV files."""

    # Raw results
    raw_path = os.path.join(output_dir, "benchmark_raw.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "dataset", "seed", "best_cost",
            "execution_time", "iterations", "feasible",
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "algorithm": r.algorithm,
                "dataset": r.dataset,
                "seed": r.seed,
                "best_cost": r.best_cost,
                "execution_time": f"{r.execution_time:.2f}",
                "iterations": r.iterations,
                "feasible": r.feasible,
            })

    # Summary RPD table
    summary_path = os.path.join(output_dir, "benchmark_rpd.csv")
    fieldnames = ["dataset", "best_known"]
    for algo in algorithms:
        fieldnames.extend([
            f"{algo}_mean", f"{algo}_best", f"{algo}_rpd",
            f"{algo}_time", f"{algo}_feasible",
        ])
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {}
            for k, v in row.items():
                if isinstance(v, float):
                    clean_row[k] = f"{v:.4f}" if math.isfinite(v) else "inf"
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)

    # Overall summary
    overall_path = os.path.join(output_dir, "benchmark_overall.csv")
    with open(overall_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "mean_rpd"])
        writer.writeheader()
        for algo in algorithms:
            writer.writerow({
                "algorithm": algo,
                "mean_rpd": f"{overall_rpd.get(algo, float('inf')):.4f}",
            })

    print(f"  Results saved to:")
    print(f"    {raw_path}")
    print(f"    {summary_path}")
    print(f"    {overall_path}")


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Paper-style ALNS-Q online benchmark runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_benchmark.py
  python run_benchmark.py --size 50 --dist heterogeneous --instances 5 --seeds 5
  python run_benchmark.py --algorithms ALNS,ALNS-Q-Lite --iterations 5000
  python run_benchmark.py --datasets file1.csv,file2.csv
        """,
    )
    parser.add_argument("--size", type=int, default=None,
                        help="Filter datasets by debris count (30, 50, 70, 100, 200)")
    parser.add_argument("--dist", type=str, default=None,
                        help="Filter by distribution (heterogeneous, clustered_outliers, normal)")
    parser.add_argument("--instances", type=int, default=3,
                        help="Max number of instances to test (default: 3)")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of independent seeds per instance (default: 3)")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Iterations per run (default: from config)")
    parser.add_argument("--algorithms", type=str, default=None,
                        help="Comma-separated algorithm names (default: all)")
    parser.add_argument("--datasets", type=str, default=None,
                        help="Comma-separated dataset filenames (overrides --size/--dist)")
    parser.add_argument("--output", type=str, default="results/benchmark",
                        help="Output directory for results")
    parser.add_argument("--base-seed", type=int, default=20260404,
                        help="Base random seed")

    args = parser.parse_args()

    # Resolve algorithms
    if args.algorithms:
        algorithms = [a.strip() for a in args.algorithms.split(",")]
        for a in algorithms:
            if a not in ALGORITHM_REGISTRY:
                print(f"ERROR: Unknown algorithm '{a}'")
                print(f"Available: {', '.join(ALGORITHM_REGISTRY.keys())}")
                sys.exit(1)
    else:
        algorithms = list(ALGORITHM_REGISTRY.keys())

    # Resolve datasets
    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",")]
    else:
        datasets = discover_datasets(
            size=args.size,
            dist=args.dist,
            max_instances=args.instances,
        )

    if not datasets:
        print("ERROR: No datasets found matching filters.")
        sys.exit(1)

    # Run benchmark
    t_total = time.time()
    results = run_benchmark(
        datasets=datasets,
        algorithms=algorithms,
        n_seeds=args.seeds,
        iterations=args.iterations,
        base_seed=args.base_seed,
        output_dir=args.output,
    )
    total_time = time.time() - t_total

    # Post-process
    rpd_rows, overall_rpd = compute_rpd_table(results, algorithms)
    print_summary_table(rpd_rows, algorithms, overall_rpd)
    save_results_csv(results, rpd_rows, algorithms, overall_rpd, args.output)

    print(f"\n  Total benchmark time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print()


if __name__ == "__main__":
    main()
