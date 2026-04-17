import csv
import math
import multiprocessing as mp
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

# Set matplotlib backend BEFORE importing anything that uses matplotlib
import matplotlib
matplotlib.use('Agg')

import config
from config import DATA_FILE
from src.algorithms.adaptive import ALNS_ada
from src.algorithms.classic import ALNS
from src.algorithms.sarsa import ALNS_SARSA
from src.core.utils import (
    build_run_summary,
    create_run_output_dir,
    dataset_sort_key,
    ensure_algorithm_dirs,
    format_algorithm_report,
    format_comparison_table,
    initialize_csv_file,
    slugify,
    stabilize_seed,
)
from src.utils.data_loader import MarineDataset
from src.utils.plot_routes import plot_routes
from src.utils.plot_convergence import plot_comparative_convergence
from src.utils.result_writer import write_result_to_csv
from src.services.training import QLearningTrainer, SarsaTrainer


NUM_RUNS = 6
BASE_SEED = 20260404
CLASSIC_ATTEMPTS = 1
RL_TRAINER_SEEDS = 1
RL_EPISODES = 1
DEFAULT_DATASETS = [
    "marine_debris_50_clustered_outliers.csv",
    "marine_debris_50_clustered_outliers_01.csv",
    "marine_debris_50_clustered_outliers_02.csv",
    "marine_debris_50_heterogeneous_01.csv",
    "marine_debris_50_heterogeneous_02.csv",
    "marine_debris_100_clustered_outliers_01.csv",
    "marine_debris_100_clustered_outliers_02.csv",
    "marine_debris_100_heterogeneous_01.csv",
    "marine_debris_100_heterogeneous_02.csv",
    "marine_debris_200_clustered_outliers_01.csv",
    "marine_debris_200_clustered_outliers_02.csv",
    "marine_debris_200_heterogeneous_01.csv",
    "marine_debris_200_heterogeneous_02.csv",
]
RUN_MODE = os.environ.get("MAIN_RUN_MODE", "sequential").strip().lower()
PARALLEL_WORKERS = int(os.environ.get("MAIN_PARALLEL_WORKERS", str(max(1, mp.cpu_count() - 1))))
RESULTS_ROOT_DIR = os.environ.get(
    "MAIN_RESULTS_ROOT",
    os.path.join("results", "comparative_runs"),
)

ALGORITHM_SPECS = [
    {
        "name": "ALNS-Q",
        "slug": "alns_q",
        "runner": "qlearning",
        "class": None,
    },
    {
        "name": "ALNS-SARSA",
        "slug": "alns_sarsa",
        "runner": "sarsa",
        "class": ALNS_SARSA,
    },
    {
        "name": "ALNS-Ada",
        "slug": "alns_ada",
        "runner": "classic",
        "class": ALNS_ada,
    },
    {
       "name": "ALNS",
        "slug": "alns",
        "runner": "classic",
        "class": ALNS,
    },
]
ALGORITHM_BY_NAME = {
    spec["name"]: spec for spec in ALGORITHM_SPECS
}
VALID_RUN_MODES = {"sequential", "parallel_by_seed"}


def print_runtime_info():
    print("torch:", torch.__version__)
    print("torch built with CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))


def get_target_datasets():
    raw_value = os.environ.get("MAIN_DATASETS", "").strip()
    if not raw_value:
        return DEFAULT_DATASETS[:]

    return [
        item.strip()
        for item in raw_value.split(",")
        if item.strip()
    ]

def print_algorithm_report(algorithm_name, result, summary):
    print(format_algorithm_report(algorithm_name, result, summary))


def print_dataset_comparison(dataset_name, summaries):
    print(format_comparison_table(dataset_name, summaries))


def write_per_run_artifacts(run_output_dir, dataset, run_data):
    spec = ALGORITHM_BY_NAME[run_data["algorithm"]]
    dirs = ensure_algorithm_dirs(Path(run_output_dir), spec["slug"])
    dataset_slug = slugify(run_data["dataset_name"])
    run_label = f"seed_{run_data['run_id']:02d}"
    dataset_run_dir = dirs["per_run_dir"] / dataset_slug / run_label
    dataset_run_dir.mkdir(parents=True, exist_ok=True)

    per_run_csv = dataset_run_dir / "result.csv"
    initialize_csv_file(per_run_csv)
    write_result_to_csv(
        dataset_name=run_data["dataset_name"],
        algorithm_name=run_data["algorithm"],
        initial_solution=run_data["result"]["initial_solution"],
        final_solution=run_data["result"]["final_solution"],
        initial_cost=run_data["result"]["initial_cost"],
        final_cost=run_data["result"]["final_cost"],
        execution_time=run_data["result"]["execution_time"],
        final_routes=run_data["result"].get("final_routes"),
        summary=run_data["summary"],
        output_file=per_run_csv,
        run_id=run_data["run_id"],
        aggregate_tag="run",
    )

    figure_dataset_dir = dirs["figures_dir"] / dataset_slug
    figure_name = f"{dataset_slug}_{run_label}.png"
    plot_routes(
        dataset,
        run_data["result"].get("final_routes") or [],
        title=f"{run_data['algorithm']} | {dataset_slug} | {run_label}",
        save_dir=str(figure_dataset_dir),
        filename=figure_name,
    )

    cost_history = run_data["result"].get("cost_history")
    if cost_history:
        history_csv = dataset_run_dir / "cost_history.csv"
        with open(history_csv, "w", newline="", encoding="utf-8") as f:
            if cost_history:
                fieldnames = list(cost_history[0].keys())
            else:
                fieldnames = ["iteration", "time_elapsed", "cost", "best_cost", "destroy", "repair"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cost_history)


def _run_classic_algorithm(dataset, algorithm_class):
    algo = algorithm_class(dataset)
    return algo.solve()


def _run_classic_algorithm_with_budget(dataset_name, algorithm_name, dataset, run_idx, algorithm_class):
    best_result = None
    total_execution_time = 0.0

    for attempt_idx in range(1, CLASSIC_ATTEMPTS + 1):
        attempt_seed = stabilize_seed(dataset_name, algorithm_name, run_idx, attempt_idx)
        random.seed(attempt_seed)
        np.random.seed(attempt_seed % (2**32 - 1))

        attempt_result = _run_classic_algorithm(dataset, algorithm_class)
        total_execution_time += attempt_result["execution_time"]

        if (
            best_result is None
            or attempt_result["final_cost"] < best_result["final_cost"]
        ):
            best_result = attempt_result

    best_result = dict(best_result)
    best_result["execution_time"] = total_execution_time
    return best_result


def _run_qlearning_algorithm(dataset_name, dataset, run_idx, run_seed):
    trainer = QLearningTrainer(
        dataset=dataset,
        q_table_name=f"{dataset_name.replace('.csv', '')}_run{run_idx}",
        seeds=RL_TRAINER_SEEDS,
        episodes=RL_EPISODES,
        iterations=config.ALNS_Q_CONFIG["iterations"],
        base_seed=run_seed,
    )
    train_output = trainer.train()
    best_result = dict(train_output.best_result)
    best_result["execution_time"] = train_output.total_execution_time
    return best_result


def _run_sarsa_algorithm(dataset_name, dataset, run_idx, run_seed):
    trainer = SarsaTrainer(
        dataset=dataset,
        q_table_name=f"{dataset_name.replace('.csv', '')}_sarsa_run{run_idx}",
        seeds=RL_TRAINER_SEEDS,
        episodes=RL_EPISODES,
        iterations=config.ALNS_Q_CONFIG["iterations"],
        base_seed=run_seed,
    )
    train_output = trainer.train()
    best_result = dict(train_output.best_result)
    best_result["execution_time"] = train_output.total_execution_time
    return best_result


def execute_single_run(dataset_name, algorithm_name, run_idx):
    spec = ALGORITHM_BY_NAME[algorithm_name]
    run_seed = stabilize_seed(dataset_name, run_idx)

    random.seed(run_seed)
    np.random.seed(run_seed % (2**32 - 1))

    dataset = MarineDataset(dataset_name)
    if spec["runner"] == "qlearning":
        result = _run_qlearning_algorithm(dataset_name, dataset, run_idx, run_seed)
    elif spec["runner"] == "sarsa":
        result = _run_sarsa_algorithm(dataset_name, dataset, run_idx, run_seed)
    else:
        result = _run_classic_algorithm_with_budget(
            dataset_name,
            algorithm_name,
            dataset,
            run_idx,
            spec["class"],
        )

    result["algorithm_name"] = algorithm_name
    summary = build_run_summary(dataset_name, dataset, result)

    cost_history = result.get("cost_history", [])
    if len(cost_history) > 500:
        step = max(1, len(cost_history) // 500)
        downsampled_history = cost_history[::step]
        if downsampled_history[-1] != cost_history[-1]:
            downsampled_history.append(cost_history[-1])
        cost_history = downsampled_history

    return {
        "dataset_name": dataset_name,
        "algorithm": algorithm_name,
        "run_id": run_idx,
        "seed": run_seed,
        "result": {
            "algorithm_name": algorithm_name,
            "initial_solution": [],
            "final_solution": [],
            "initial_cost": result["initial_cost"],
            "final_cost": result["final_cost"],
            "execution_time": result["execution_time"],
            "final_routes": result.get("final_routes") or [],
            "cost_history": cost_history,
        },
        "summary": summary,
    }


def write_master_run_row(master_csv_path, run_data):
    write_result_to_csv(
        dataset_name=run_data["dataset_name"],
        algorithm_name=run_data["algorithm"],
        initial_solution=run_data["result"]["initial_solution"],
        final_solution=run_data["result"]["final_solution"],
        initial_cost=run_data["result"]["initial_cost"],
        final_cost=run_data["result"]["final_cost"],
        execution_time=run_data["result"]["execution_time"],
        final_routes=run_data["result"].get("final_routes"),
        summary=run_data["summary"],
        output_file=master_csv_path,
        run_id=run_data["run_id"],
        aggregate_tag="run",
    )


def summarize_algorithm_runs(dataset_name, dataset, algorithm_name, run_results):
    feasible_runs = [
        item for item in run_results
        if item["summary"]["feasible"] and math.isfinite(item["result"]["final_cost"])
    ]
    best_run = min(
        feasible_runs if feasible_runs else run_results,
        key=lambda item: item["result"]["final_cost"]
    )

    mean_cost_values = [item["result"]["final_cost"] for item in feasible_runs]
    mean_time_values = [item["result"]["execution_time"] for item in run_results]
    mean_util_values = [item["summary"]["avg_capacity_util_pct"] for item in run_results]
    mean_tw_values = [item["summary"]["total_tw_violation_h"] for item in run_results]

    mean_cost = (
        sum(mean_cost_values) / len(mean_cost_values)
        if mean_cost_values else math.inf
    )
    mean_execution_time = (
        sum(mean_time_values) / len(mean_time_values)
        if mean_time_values else math.inf
    )
    mean_avg_capacity_util_pct = (
        sum(mean_util_values) / len(mean_util_values)
        if mean_util_values else 0.0
    )
    mean_total_tw_violation_h = (
        sum(mean_tw_values) / len(mean_tw_values)
        if mean_tw_values else 0.0
    )
    feasible_run_count = len(feasible_runs)

    print(
        f"{algorithm_name} summary over {NUM_RUNS} runs: "
        f"best={best_run['result']['final_cost']:.2f} | "
        f"mean={mean_cost:.2f} | "
        f"feasible_runs={feasible_run_count}/{NUM_RUNS}"
    )
    print_algorithm_report(
        f"{algorithm_name} Best Run",
        best_run["result"],
        best_run["summary"]
    )

    return {
        "scope": "dataset",
        "dataset": dataset_name,
        "algorithm": algorithm_name,
        "runs": len(run_results),
        "feasible_runs": feasible_run_count,
        "best_cost": best_run["result"]["final_cost"],
        "mean_cost": mean_cost,
        "best_execution_time": best_run["result"]["execution_time"],
        "mean_execution_time": mean_execution_time,
        "mean_avg_capacity_util_pct": mean_avg_capacity_util_pct,
        "mean_total_tw_violation_h": mean_total_tw_violation_h,
        "best_summary": best_run["summary"],
    }


def build_overall_summary_rows(all_run_data):
    rows = []

    for spec in ALGORITHM_SPECS:
        algorithm_name = spec["name"]
        algorithm_runs = [
            item for item in all_run_data
            if item["algorithm"] == algorithm_name
        ]
        feasible_runs = [
            item for item in algorithm_runs
            if item["summary"]["feasible"] and math.isfinite(item["result"]["final_cost"])
        ]
        best_run = min(
            feasible_runs if feasible_runs else algorithm_runs,
            key=lambda item: item["result"]["final_cost"]
        )

        mean_cost_values = [item["result"]["final_cost"] for item in feasible_runs]
        mean_time_values = [item["result"]["execution_time"] for item in algorithm_runs]
        mean_util_values = [item["summary"]["avg_capacity_util_pct"] for item in algorithm_runs]
        mean_tw_values = [item["summary"]["total_tw_violation_h"] for item in algorithm_runs]

        rows.append({
            "scope": "overall",
            "dataset": "ALL",
            "algorithm": algorithm_name,
            "runs": len(algorithm_runs),
            "feasible_runs": len(feasible_runs),
            "best_cost": best_run["result"]["final_cost"],
            "mean_cost": (
                sum(mean_cost_values) / len(mean_cost_values)
                if mean_cost_values else math.inf
            ),
            "best_execution_time": best_run["result"]["execution_time"],
            "mean_execution_time": (
                sum(mean_time_values) / len(mean_time_values)
                if mean_time_values else math.inf
            ),
            "mean_avg_capacity_util_pct": (
                sum(mean_util_values) / len(mean_util_values)
                if mean_util_values else 0.0
            ),
            "mean_total_tw_violation_h": (
                sum(mean_tw_values) / len(mean_tw_values)
                if mean_tw_values else 0.0
            ),
        })

    return rows


def write_comparison_summary(summary_path, summary_rows):
    fieldnames = [
        "scope",
        "dataset",
        "algorithm",
        "runs",
        "feasible_runs",
        "best_cost",
        "mean_cost",
        "best_execution_time",
        "mean_execution_time",
        "mean_avg_capacity_util_pct",
        "mean_total_tw_violation_h",
    ]

    with open(summary_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({
                key: row.get(key, "")
                for key in fieldnames
            })


def run_dataset_sequential(dataset_name, dataset, run_output_dir, master_csv_path):
    algorithm_runs = {spec["name"]: [] for spec in ALGORITHM_SPECS}

    for spec in ALGORITHM_SPECS:
        algorithm_name = spec["name"]
        print(f"Running {algorithm_name}...")

        for run_idx in range(1, NUM_RUNS + 1):
            run_seed = stabilize_seed(dataset_name, run_idx)
            print(f"  Run {run_idx}/{NUM_RUNS} | seed={run_seed}")

            run_data = execute_single_run(dataset_name, algorithm_name, run_idx)
            write_master_run_row(master_csv_path, run_data)
            write_per_run_artifacts(run_output_dir, dataset, run_data)
            algorithm_runs[algorithm_name].append(run_data)

    return [
        summarize_algorithm_runs(dataset_name, dataset, spec["name"], algorithm_runs[spec["name"]])
        for spec in ALGORITHM_SPECS
    ], [
        item
        for items in algorithm_runs.values()
        for item in items
    ]


def run_dataset_parallel_by_seed(dataset_name, dataset, run_output_dir, master_csv_path):
    import concurrent.futures
    algorithm_runs = {spec["name"]: [] for spec in ALGORITHM_SPECS}
    max_workers = max(1, PARALLEL_WORKERS)

    print(f"Running in parallel_by_seed mode with {max_workers} workers")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for run_idx in range(1, NUM_RUNS + 1):
            for spec in ALGORITHM_SPECS:
                future = executor.submit(
                    execute_single_run,
                    dataset_name,
                    spec["name"],
                    run_idx,
                )
                future_map[future] = (run_idx, spec["name"])

        for future in concurrent.futures.as_completed(future_map):
            run_idx, algorithm_name = future_map[future]
            run_data = future.result()
            print(
                f"  Run {run_idx}/{NUM_RUNS} - {algorithm_name} done | "
                f"cost={run_data['result']['final_cost']:.2f} | "
                f"time={run_data['result']['execution_time']:.2f}s"
            )
            write_master_run_row(master_csv_path, run_data)
            write_per_run_artifacts(run_output_dir, dataset, run_data)
            algorithm_runs[algorithm_name].append(run_data)
        
        executor.shutdown(wait=True)

    return [
        summarize_algorithm_runs(dataset_name, dataset, spec["name"], algorithm_runs[spec["name"]])
        for spec in ALGORITHM_SPECS
    ], [
        item
        for items in algorithm_runs.values()
        for item in items
    ]


def validate_run_mode():
    if RUN_MODE not in VALID_RUN_MODES:
        valid_modes_txt = ", ".join(sorted(VALID_RUN_MODES))
        raise ValueError(
            f"Unsupported MAIN_RUN_MODE='{RUN_MODE}'. "
            f"Expected one of: {valid_modes_txt}"
        )


def main():
    validate_run_mode()

    run_output_dir = create_run_output_dir(RESULTS_ROOT_DIR)
    master_csv_path = initialize_csv_file(run_output_dir / "all_runs.csv")
    comparison_summary_path = run_output_dir / "comparison_summary.csv"

    print_runtime_info()
    print("Marine Debris Collection - Comparative ALNS Study")
    print("=" * 60)
    print(f"Run mode: {RUN_MODE}")
    print(f"Run output dir: {run_output_dir}")
    print(f"Runs per algorithm: {NUM_RUNS}")
    print(f"Classic attempts per seed: {CLASSIC_ATTEMPTS}")
    print(f"RL train seeds: {RL_TRAINER_SEEDS} | RL episodes: {RL_EPISODES}")

    target_datasets = get_target_datasets()
    csv_files = sorted(target_datasets, key=dataset_sort_key)

    comparison_rows = []
    all_run_data = []

    for csv_file in csv_files:
        csv_path = Path(DATA_FILE) / csv_file
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        print("=" * 60)
        print(f"Running dataset: {csv_file}")

        dataset = MarineDataset(csv_file)
        print(
            f"Loaded {len(dataset.debris_indices)} debris points | "
            f"fleet_count={len(dataset.fleets)}"
        )

        if RUN_MODE == "parallel_by_seed":
            dataset_summaries, dataset_run_data = run_dataset_parallel_by_seed(
                csv_file,
                dataset,
                run_output_dir,
                master_csv_path,
            )
        else:
            dataset_summaries, dataset_run_data = run_dataset_sequential(
                csv_file,
                dataset,
                run_output_dir,
                master_csv_path,
            )

        comparison_rows.extend(dataset_summaries)
        all_run_data.extend(dataset_run_data)
        print_dataset_comparison(csv_file, dataset_summaries)
        
        plot_comparative_convergence(dataset_run_data, csv_file, run_output_dir)

    comparison_rows.extend(build_overall_summary_rows(all_run_data))
    write_comparison_summary(comparison_summary_path, comparison_rows)

    print("All experiments completed!")
    print(f"Run artifacts saved to {run_output_dir}")
    print(f"Master run CSV: {master_csv_path}")
    print(f"Comparison summary: {comparison_summary_path}")
    sys.exit(0)


if __name__ == "__main__":
    mp.freeze_support()
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
