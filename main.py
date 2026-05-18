import csv
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


# Set matplotlib backend BEFORE importing anything that uses matplotlib
import matplotlib
matplotlib.use('Agg')

import config
from config import DATA_FILE
from src.algorithms import ALNS, ALNS_ada, ALNS_ada_paper
from src.algorithms.rl.online_q import ALNS_RL_OnlinePaperQ
from src.algorithms.sarsa import ALNS_SARSA, SARSAOperatorSelector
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
from src.utils.result_writer import write_comparison_summary_csv
from src.services.training import RLTrainer

try:
    from src.algorithms.q_lite import ALNS_Q_Lite
except ModuleNotFoundError:
    ALNS_Q_Lite = None


DEFAULT_TEST_NUM_RUNS = 5
BASE_SEED = int(os.environ.get("MAIN_BASE_SEED", "20260404"))
CLASSIC_ATTEMPTS = 1
RL_TRAIN_SEEDS = int(os.environ.get("MAIN_RL_TRAIN_SEEDS", os.environ.get("MAIN_RL_TRAINER_SEEDS", "3")))
RL_EVAL_SEEDS = int(os.environ.get("MAIN_RL_EVAL_SEEDS", "5"))
RL_EPISODES = int(os.environ.get("MAIN_RL_EPISODES", "7"))
RL_EVAL_TAU = float(os.environ.get("MAIN_RL_EVAL_TAU", os.environ.get("MAIN_RL_EVAL_EPSILON", "0.05")))
RL_TRAIN_ITERATIONS = int(os.environ.get("MAIN_RL_TRAIN_ITERATIONS", "15000"))
RL_EVAL_ITERATIONS = int(os.environ.get("MAIN_RL_EVAL_ITERATIONS", str(config.ALNS_Q_CONFIG["iterations"])))
RL_RESUME_TRAINING = os.environ.get("MAIN_RESUME_TRAINING", "1").strip().lower() not in {"0", "false", "no"}
RL_RESUME_MODE = os.environ.get("MAIN_RESUME_MODE", "strict").strip().lower()
RL_ARTIFACT_TAG = os.environ.get("MAIN_RL_TAG", "").strip()
CHECKPOINT_ROOT_DIR = Path(os.environ.get("MAIN_CHECKPOINT_ROOT", os.path.join("results", "training_checkpoints")))
DEFAULT_DATASETS = [
    "marine_debris_50_heterogeneous_01.csv",
    "marine_debris_50_heterogeneous_02.csv",
    "marine_debris_50_heterogeneous_03.csv",
    "marine_debris_50_heterogeneous_04.csv",
    "marine_debris_50_heterogeneous_05.csv",
    "marine_debris_50_heterogeneous_06.csv",
    "marine_debris_50_heterogeneous_07.csv",
    "marine_debris_50_heterogeneous_08.csv",
    "marine_debris_50_heterogeneous_09.csv",
    "marine_debris_50_heterogeneous_10.csv",
    "marine_debris_70_heterogeneous_01.csv",
    "marine_debris_70_heterogeneous_02.csv",
    "marine_debris_70_heterogeneous_03.csv",
    "marine_debris_70_heterogeneous_04.csv",
    "marine_debris_70_heterogeneous_05.csv",
    "marine_debris_70_heterogeneous_06.csv",
    "marine_debris_70_heterogeneous_07.csv",
    "marine_debris_70_heterogeneous_08.csv",
    "marine_debris_70_heterogeneous_09.csv",
    "marine_debris_70_heterogeneous_10.csv",
    "marine_debris_50_clustered_outliers_01.csv",
    "marine_debris_50_clustered_outliers_02.csv",
    "marine_debris_50_clustered_outliers_03.csv",
    "marine_debris_50_clustered_outliers_04.csv",
    "marine_debris_50_clustered_outliers_05.csv",
    "marine_debris_50_clustered_outliers_06.csv",
    "marine_debris_50_clustered_outliers_07.csv",
]
DEFAULT_TRAIN_DATASETS = [
    "train/50_clustered/marine_debris_50_clustered_outliers_04.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_05.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_06.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_07.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_08.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_09.csv",
    "train/50_clustered/marine_debris_50_clustered_outliers_10.csv",
]
DEFAULT_TEST_DATASETS = [
    "test/50_clustered/marine_debris_50_clustered_outliers_01.csv",
    "test/50_clustered/marine_debris_50_clustered_outliers_02.csv",
]
DEFAULT_VAL_DATASETS = [
    "val/50_clustered/marine_debris_50_clustered_outliers_03.csv",
]
RUN_MODE = os.environ.get("MAIN_RUN_MODE", "sequential").strip().lower()
RL_PHASE = os.environ.get("MAIN_RL_PHASE", "training").strip().lower()
PARALLEL_WORKERS = int(os.environ.get("MAIN_PARALLEL_WORKERS", str(max(1, mp.cpu_count() - 1))))
RESULTS_ROOT_DIR = os.environ.get(
    "MAIN_RESULTS_ROOT",
    os.path.join("results", "comparative_runs"),
)

ALGORITHM_SPECS = [
    {
        "name": "RL-TrainValTest (ALNS-Q)",
        "slug": "rl_train_val_test",
        "runner": "qlearning",
        "class": None,
    },
    *([
        {
            "name": "ALNS-Q-Lite",
            "slug": "alns_q_lite",
            "runner": "qlearning",
            "class": ALNS_Q_Lite,
        }
    ] if ALNS_Q_Lite is not None else []),
    #{
        #"name": "ALNS-SARSA",
        #"slug": "alns_sarsa",
        #"runner": "sarsa",
        #"class": ALNS_SARSA,
    #},
    {
        "name": "RL-Online-Learning",
        "slug": "rl_online_learning",
        "runner": "qlearning",
        "class": ALNS_RL_OnlinePaperQ,
    },
    {
        "name": "ALNS-Ada",
        "slug": "alns_ada",
        "runner": "classic",
        "class": ALNS_ada,
    },
    {
        "name": "ALNS_ada_paper",
        "slug": "alns_ada_paper",
        "runner": "classic",
        "class": ALNS_ada_paper,
    },
    {
       "name": "ALNS",
        "slug": "alns",
        "runner": "classic",
        "class": ALNS,
    },
]

_main_algs = os.environ.get("MAIN_ALGORITHMS", "").strip()
if _main_algs:
    _allowed_algs = [alg.strip() for alg in _main_algs.split(",") if alg.strip()]
    if _allowed_algs:
        ALGORITHM_SPECS = [spec for spec in ALGORITHM_SPECS if spec["name"] in _allowed_algs]

ALGORITHM_BY_NAME = {
    spec["name"]: spec for spec in ALGORITHM_SPECS
}
VALID_RUN_MODES = {"sequential", "parallel_by_seed"}
VALID_RL_PHASES = {"training", "online", "all"}
VALID_RESUME_MODES = {"strict", "warm_start"}


def normalize_rl_phase(raw_phase):
    alias_map = {
        "train": "training",
        "training": "training",
        "val": "online",
        "test": "online",
        "eval": "online",
        "evaluate": "online",
        "online": "online",
        "all": "all",
    }
    return alias_map.get(raw_phase, raw_phase)


RL_PHASE = normalize_rl_phase(RL_PHASE)


def print_runtime_info():
    try:
        import torch
        print("torch:", torch.__version__)
        print("torch built with CUDA:", torch.version.cuda)
        print("CUDA available:", torch.cuda.is_available())
    except ImportError:
        print("torch not installed")


def get_target_datasets():
    if RL_PHASE == "training":
        phase_key = "MAIN_TRAIN_DATASETS"
    elif RL_PHASE == "all":
        phase_key = "MAIN_ALL_DATASETS"
    else:
        phase_key = "MAIN_ONLINE_DATASETS"
    raw_value = os.environ.get(phase_key, "").strip()
    if not raw_value:
        raw_value = os.environ.get("MAIN_DATASETS", "").strip()
    if not raw_value:
        if RL_PHASE == "training":
            return DEFAULT_TRAIN_DATASETS[:]
        if RL_PHASE == "online":
            return DEFAULT_VAL_DATASETS[:] + DEFAULT_TEST_DATASETS[:]
        if RL_PHASE == "all":
            return DEFAULT_TRAIN_DATASETS[:] + DEFAULT_VAL_DATASETS[:] + DEFAULT_TEST_DATASETS[:]
        return DEFAULT_DATASETS[:]

    return [
        item.strip()
        for item in raw_value.split(",")
        if item.strip()
    ]


def get_rl_q_table_name(dataset_or_name):
    if isinstance(dataset_or_name, str):
        csv_filename = dataset_or_name
    else:
        csv_filename = getattr(dataset_or_name, "csv_filename", "")
    base_name = os.path.splitext(os.path.basename(csv_filename))[0]
    if base_name.startswith("marine_debris_"):
        base_name = base_name[len("marine_debris_"):]
    base_name = re.sub(r"_\d{2}$", "", base_name)
    if not base_name:
        raise ValueError("Cannot derive RL Q-table name from dataset filename.")
    return base_name


def get_full_q_table_name(dataset_or_name, spec):
    base_name = get_rl_q_table_name(dataset_or_name)
    if spec["slug"] == "alns_sarsa":
        full_name = f"{base_name}_sarsa"
    elif spec["slug"] == "alns_q_lite":
        full_name = f"{base_name}_q_lite"
    else:
        full_name = base_name
    if RL_ARTIFACT_TAG:
        full_name = f"{full_name}_{slugify(RL_ARTIFACT_TAG)}"
    return full_name


def group_datasets_by_rl_family(dataset_names):
    grouped = {}
    for dataset_name in dataset_names:
        family_name = get_rl_q_table_name(dataset_name)
        grouped.setdefault(family_name, []).append(dataset_name)
    return grouped


def order_datasets_for_run(dataset_names):
    ordered = sorted(dataset_names, key=dataset_sort_key)
    if RL_PHASE != "training":
        return ordered

    grouped = group_datasets_by_rl_family(ordered)
    family_names = sorted(grouped.keys())
    rng = random.Random(BASE_SEED)
    rng.shuffle(family_names)

    global RL_EPISODES, RL_RESUME_TRAINING
    do_round_robin = os.environ.get("MAIN_ROUND_ROBIN", "1") == "1"

    scheduled = []
    if do_round_robin and RL_EPISODES > 1:
        RL_RESUME_TRAINING = False
        epochs = RL_EPISODES
        RL_EPISODES = 1
        print(f" Round-Robin Mode Activated: Replicating dataset sequence for {epochs} global epochs. Internal checkpoints disabled.")
        
        for _ in range(epochs):
            for family_name in family_names:
                family_datasets = grouped[family_name][:]
                rng.shuffle(family_datasets)
                scheduled.extend(family_datasets)
    else:
        for family_name in family_names:
            family_datasets = grouped[family_name][:]
            rng.shuffle(family_datasets)
            scheduled.extend(family_datasets)
    return scheduled


def get_num_runs():
    default_runs = 1 if RL_PHASE == "training" else DEFAULT_TEST_NUM_RUNS
    return int(os.environ.get("MAIN_NUM_RUNS", str(default_runs)))


def get_effective_run_mode():
    if RL_PHASE == "training" and RUN_MODE != "sequential":
        return "sequential"
    return RUN_MODE


def get_checkpoint_path(algorithm_name, q_table_name):
    checkpoint_slug = slugify(f"{algorithm_name}_{q_table_name}")
    return CHECKPOINT_ROOT_DIR / f"{checkpoint_slug}.json"


def make_episode_key(dataset_name, run_idx, seed, episode):
    return f"{dataset_name}|run{run_idx}|seed{seed}|ep{episode}"


def make_run_key(dataset_name, run_idx):
    return f"{dataset_name}|run{run_idx}"


def load_training_checkpoint(algorithm_name, q_table_name):
    checkpoint_path = get_checkpoint_path(algorithm_name, q_table_name)
    if not checkpoint_path.exists():
        return {
            "algorithm": algorithm_name,
            "q_table_name": q_table_name,
            "completed_units": [],
            "completed_runs": {},
            "partial_runs": {},
        }

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("algorithm") != algorithm_name or data.get("q_table_name") != q_table_name:
        raise ValueError(
            f"Checkpoint mismatch at {checkpoint_path}: "
            f"expected ({algorithm_name}, {q_table_name}) but found "
            f"({data.get('algorithm')}, {data.get('q_table_name')})."
        )
    data.setdefault("completed_units", [])
    data.setdefault("completed_runs", {})
    data.setdefault("partial_runs", {})
    return data


def save_training_checkpoint(algorithm_name, q_table_name, checkpoint_state):
    checkpoint_path = get_checkpoint_path(algorithm_name, q_table_name)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(checkpoint_state)
    payload["algorithm"] = algorithm_name
    payload["q_table_name"] = q_table_name
    payload["completed_units"] = sorted(set(payload.get("completed_units", [])))
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def initialize_checkpoint_state(algorithm_name, q_table_name, dataset_names, num_runs):
    checkpoint_state = load_training_checkpoint(algorithm_name, q_table_name)
    checkpoint_state["plan"] = {
        "datasets": list(dataset_names),
        "num_runs": int(num_runs),
        "seeds": int(RL_TRAIN_SEEDS),
        "eval_seeds": int(RL_EVAL_SEEDS),
        "episodes": int(RL_EPISODES),
        "train_iterations": int(RL_TRAIN_ITERATIONS),
        "eval_iterations": int(RL_EVAL_ITERATIONS),
        "resume_mode": RL_RESUME_MODE,
    }
    save_training_checkpoint(algorithm_name, q_table_name, checkpoint_state)
    return checkpoint_state


def checkpoint_should_skip_unit(checkpoint_state, dataset_name, run_idx, seed, episode):
    episode_key = make_episode_key(dataset_name, run_idx, seed, episode)
    return episode_key in set(checkpoint_state.get("completed_units", []))


def get_partial_run_state(checkpoint_state, dataset_name, run_idx):
    return checkpoint_state.get("partial_runs", {}).get(make_run_key(dataset_name, run_idx))


def get_completed_run_data(checkpoint_state, dataset_name, run_idx):
    return checkpoint_state.get("completed_runs", {}).get(make_run_key(dataset_name, run_idx))


def is_run_fully_completed(checkpoint_state, dataset_name, run_idx):
    for seed in range(1, RL_TRAIN_SEEDS + 1):
        for episode in range(1, RL_EPISODES + 1):
            if not checkpoint_should_skip_unit(checkpoint_state, dataset_name, run_idx, seed, episode):
                return False
    return True


def rebuild_run_data_from_partial_state(dataset_name, algorithm_name, run_idx, dataset, partial_state):
    result = dict(partial_state["best_result"])
    result["algorithm_name"] = algorithm_name
    summary = build_run_summary(dataset_name, dataset, result)
    cost_history = result.get("cost_history", [])

    return {
        "dataset_name": dataset_name,
        "algorithm": algorithm_name,
        "run_id": run_idx,
        "seed": stabilize_seed(dataset_name, run_idx),
        "result": {
            "algorithm_name": algorithm_name,
            "initial_solution": [],
            "final_solution": [],
            "initial_cost": result["initial_cost"],
            "final_cost": result["final_cost"],
            "execution_time": partial_state["total_execution_time"],
            "final_routes": result.get("final_routes") or [],
            "cost_history": cost_history,
        },
        "summary": summary,
    }


def update_checkpoint_after_episode(
    algorithm_name,
    q_table_name,
    checkpoint_state,
    dataset_name,
    run_idx,
    event,
):
    episode_key = make_episode_key(dataset_name, run_idx, event["seed"], event["episode"])
    completed_units = set(checkpoint_state.get("completed_units", []))
    completed_units.add(episode_key)
    checkpoint_state["completed_units"] = sorted(completed_units)
    checkpoint_state.setdefault("partial_runs", {})[make_run_key(dataset_name, run_idx)] = {
        "best_result": event["best_result"],
        "episode_results": event["episode_results"],
        "total_execution_time": event["total_execution_time"],
    }
    save_training_checkpoint(algorithm_name, q_table_name, checkpoint_state)


def finalize_checkpoint_run(
    algorithm_name,
    q_table_name,
    checkpoint_state,
    dataset_name,
    run_idx,
    run_data,
):
    run_key = make_run_key(dataset_name, run_idx)
    checkpoint_state.setdefault("completed_runs", {})[run_key] = run_data
    checkpoint_state.setdefault("partial_runs", {}).pop(run_key, None)
    save_training_checkpoint(algorithm_name, q_table_name, checkpoint_state)


def count_completed_units_for_plan(checkpoint_state, dataset_names, num_runs):
    completed = 0
    for dataset_name in dataset_names:
        for run_idx in range(1, num_runs + 1):
            for seed in range(1, RL_TRAIN_SEEDS + 1):
                for episode in range(1, RL_EPISODES + 1):
                    if checkpoint_should_skip_unit(checkpoint_state, dataset_name, run_idx, seed, episode):
                        completed += 1
    return completed


def print_training_plan_summary(algorithm_name, q_table_name, dataset_names, num_runs, checkpoint_state):
    total_solves = len(dataset_names) * num_runs * RL_TRAIN_SEEDS * RL_EPISODES
    completed_solves = count_completed_units_for_plan(checkpoint_state, dataset_names, num_runs)
    remaining_solves = max(0, total_solves - completed_solves)
    print(f"[TRAIN PLAN] algorithm={algorithm_name} | family={q_table_name}")
    print(f"[TRAIN PLAN] datasets={len(dataset_names)} | runs={num_runs} | seeds={RL_TRAIN_SEEDS} | episodes={RL_EPISODES}")
    print(f"[TRAIN PLAN] target_solves={total_solves} | completed={completed_solves} | remaining={remaining_solves}")

def print_algorithm_report(algorithm_name, result, summary):
    print(format_algorithm_report(algorithm_name, result, summary))


def print_dataset_comparison(dataset_name, summaries):
    print(format_comparison_table(dataset_name, summaries))


def _truthy(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _finite_float(value, default=0.0):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def summarize_operator_history(cost_history):
    def _parse_finite(value):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None

    def _normalize_action_fields(row):
        action = row.get("action_name") or row.get("action") or ""
        destroy = row.get("destroy", "") or ""
        repair = row.get("repair", "") or ""

        # RL logs often store combo as "destroy+repair" in action_name.
        if action and ("+" in action):
            left, right = action.split("+", 1)
            if not destroy:
                destroy = left.strip()
            if not repair:
                repair = right.strip()

        if not action:
            if destroy and repair:
                action = f"{destroy}+{repair}"
            elif destroy:
                action = destroy
            elif repair:
                action = repair
            else:
                action = "unknown"
        return action, destroy, repair

    grouped = {}
    prev_best = None
    for row in cost_history:
        action, destroy, repair = _normalize_action_fields(row)
        best_value = _parse_finite(row.get("best_cost"))
        inferred_improved = False
        inferred_best_delta = 0.0
        if best_value is not None and (prev_best is None or best_value < prev_best - 1e-9):
            inferred_improved = prev_best is not None
            inferred_best_delta = 0.0 if prev_best is None else prev_best - best_value
        if best_value is not None:
            prev_best = best_value

        if "improved_best" in row:
            improved = _truthy(row.get("improved_best", False))
        else:
            improved = inferred_improved

        if "best_delta" in row:
            best_delta = _finite_float(row.get("best_delta", 0.0))
        else:
            best_delta = inferred_best_delta

        if "delta_cost" in row:
            delta_cost = _finite_float(row.get("delta_cost", 0.0))
        else:
            old_cost = _parse_finite(row.get("old_cost"))
            candidate_cost = _parse_finite(row.get("candidate_cost"))
            candidate_feasible = _truthy(row.get("candidate_feasible", False))
            delta_cost = (old_cost - candidate_cost) if (
                candidate_feasible and old_cost is not None and candidate_cost is not None
            ) else 0.0

        key = action
        item = grouped.setdefault(key, {
            "action": action,
            "destroy": destroy,
            "repair": repair,
            "attempts": 0,
            "accepted": 0,
            "candidate_feasible": 0,
            "improved_best": 0,
            "reward_sum": 0.0,
            "delta_sum": 0.0,
            "best_delta_sum": 0.0,
            "q_sum": 0.0,
            "strength_sum": 0.0,
            "vessel_drop": 0,
            "soft_bridge": 0,
            "infeasible_bridge": 0,
            "candidate_over_sum": 0.0,
            "candidate_tw_sum": 0.0,
        })
        item["attempts"] += 1
        item["accepted"] += int(_truthy(row.get("accepted", False)))
        item["candidate_feasible"] += int(_truthy(row.get("candidate_feasible", False)))
        item["improved_best"] += int(improved)
        item["reward_sum"] += _finite_float(row.get("reward", 0.0))
        item["delta_sum"] += delta_cost
        item["best_delta_sum"] += best_delta
        item["q_sum"] += _finite_float(row.get("q", 0.0))
        item["strength_sum"] += _finite_float(row.get("strength", 0.0))
        item["vessel_drop"] += int(_truthy(row.get("vessel_drop", False)))
        item["soft_bridge"] += int(_truthy(row.get("soft_bridge_accepted", False)))
        item["infeasible_bridge"] += int(_truthy(row.get("infeasible_bridge_accepted", False)))
        item["candidate_over_sum"] += _finite_float(row.get("candidate_over_ratio", 0.0))
        item["candidate_tw_sum"] += _finite_float(row.get("candidate_tw_violation_h", 0.0))

    summary = []
    for item in grouped.values():
        attempts = max(1, item["attempts"])
        summary.append({
            "action": item["action"],
            "destroy": item["destroy"],
            "repair": item["repair"],
            "attempts": item["attempts"],
            "accepted_rate": item["accepted"] / attempts,
            "feasible_rate": item["candidate_feasible"] / attempts,
            "best_improve_rate": item["improved_best"] / attempts,
            "mean_reward": item["reward_sum"] / attempts,
            "mean_delta_cost": item["delta_sum"] / attempts,
            "mean_best_delta": item["best_delta_sum"] / attempts,
            "mean_q": item["q_sum"] / attempts,
            "mean_strength": item["strength_sum"] / attempts,
            "vessel_drop_rate": item["vessel_drop"] / attempts,
            "soft_bridge_rate": item["soft_bridge"] / attempts,
            "infeasible_bridge_rate": item["infeasible_bridge"] / attempts,
            "mean_candidate_over_ratio": item["candidate_over_sum"] / attempts,
            "mean_candidate_tw_h": item["candidate_tw_sum"] / attempts,
        })
    summary.sort(key=lambda row: (row["best_improve_rate"], row["mean_best_delta"], row["attempts"]), reverse=True)
    return summary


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

        operator_summary = summarize_operator_history(cost_history)
        if operator_summary:
            summary_csv = dataset_run_dir / "operator_summary.csv"
            with open(summary_csv, "w", newline="", encoding="utf-8") as f:
                fieldnames = list(operator_summary[0].keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(operator_summary)

    training_progress = run_data["result"].get("training_progress")
    if training_progress:
        progress_csv = dataset_run_dir / "training_progress.csv"
        fieldnames = [
            "dataset",
            "algorithm",
            "run_id",
            "seed",
            "episode",
            "final_cost",
            "execution_time",
            "tau",
            "q_table_path",
        ]
        with open(progress_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in training_progress:
                writer.writerow({
                    "dataset": run_data["dataset_name"],
                    "algorithm": run_data["algorithm"],
                    "run_id": run_data["run_id"],
                    "seed": row.get("seed", ""),
                    "episode": row.get("episode", ""),
                    "final_cost": row.get("final_cost", ""),
                    "execution_time": row.get("execution_time", ""),
                    "tau": row.get("tau", row.get("epsilon", "")),
                    "q_table_path": row.get("q_table_path", ""),
                })

        summary_csv = dataset_run_dir / "training_progress_summary.csv"
        first_cost = training_progress[0]["final_cost"]
        last_cost = training_progress[-1]["final_cost"]
        best_cost = min(row["final_cost"] for row in training_progress)
        improvement_pct = 0.0
        if first_cost not in (None, 0) and math.isfinite(first_cost):
            improvement_pct = ((first_cost - best_cost) / abs(first_cost)) * 100.0
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset",
                    "algorithm",
                    "run_id",
                    "episodes_logged",
                    "first_cost",
                    "last_cost",
                    "best_cost",
                    "improvement_pct",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "dataset": run_data["dataset_name"],
                "algorithm": run_data["algorithm"],
                "run_id": run_data["run_id"],
                "episodes_logged": len(training_progress),
                "first_cost": first_cost,
                "last_cost": last_cost,
                "best_cost": best_cost,
                "improvement_pct": improvement_pct,
            })


def _run_classic_algorithm(dataset, algorithm_class):
    algo = algorithm_class(dataset)
    iters = RL_TRAIN_ITERATIONS if RL_PHASE == "training" else RL_EVAL_ITERATIONS
    return algo.solve(iterations=iters)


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


def _run_qlearning_algorithm(
    dataset_name,
    dataset,
    run_idx,
    run_seed,
    q_table_name,
    algorithm_class=None,
    checkpoint_state=None,
    progress_callback=None,
    episode_start_callback=None,
):
    
    trainer_kwargs = {
        "dataset": dataset,
        "q_table_name": q_table_name,
        "seeds": RL_TRAIN_SEEDS if RL_PHASE == "training" else 1,
        "episodes": RL_EPISODES if RL_PHASE == "training" else 1,
        "iterations": RL_TRAIN_ITERATIONS if RL_PHASE == "training" else RL_EVAL_ITERATIONS,
        "base_seed": run_seed,
    }
    if algorithm_class is not None:
        trainer_kwargs["solver_class"] = algorithm_class
        # if the algorithm class specifies its own selector, let trainer know:
        if hasattr(algorithm_class, 'selector_class'):
            trainer_kwargs["selector_class"] = algorithm_class.selector_class

    trainer = RLTrainer(**trainer_kwargs)
    if RL_PHASE == "training":
        initial_state = get_partial_run_state(checkpoint_state, dataset_name, run_idx) if checkpoint_state else None
        output = trainer.train(
            should_skip=(
                (lambda seed, episode: checkpoint_should_skip_unit(
                    checkpoint_state, dataset_name, run_idx, seed, episode
                ))
                if checkpoint_state else None
            ),
            progress_callback=progress_callback,
            initial_state=initial_state,
            episode_start_callback=episode_start_callback,
        )
    else:
        output = trainer.evaluate(tau_override=RL_EVAL_TAU)
    best_result = dict(output.best_result)
    if RL_PHASE == "training":
        best_result["execution_time"] = output.total_execution_time
    else:
        eval_runs = max(1, len(output.episode_results))
        best_result["execution_time"] = output.total_execution_time / eval_runs
    best_result["training_progress"] = list(output.episode_results)
    return best_result


def _run_sarsa_algorithm(
    dataset_name,
    dataset,
    run_idx,
    run_seed,
    q_table_name,
    checkpoint_state=None,
    progress_callback=None,
    episode_start_callback=None,
):
    trainer = RLTrainer(
        dataset=dataset,
        q_table_name=q_table_name,
        seeds=RL_TRAIN_SEEDS if RL_PHASE == "training" else 1,
        episodes=RL_EPISODES if RL_PHASE == "training" else 1,
        iterations=RL_TRAIN_ITERATIONS if RL_PHASE == "training" else RL_EVAL_ITERATIONS,
        base_seed=run_seed,
        algorithm_label="sarsa",
        solver_class=ALNS_SARSA,
        selector_class=SARSAOperatorSelector,
    )
    if RL_PHASE == "training":
        initial_state = get_partial_run_state(checkpoint_state, dataset_name, run_idx) if checkpoint_state else None
        output = trainer.train(
            should_skip=(
                (lambda seed, episode: checkpoint_should_skip_unit(
                    checkpoint_state, dataset_name, run_idx, seed, episode
                ))
                if checkpoint_state else None
            ),
            progress_callback=progress_callback,
            initial_state=initial_state,
            episode_start_callback=episode_start_callback,
        )
    else:
        output = trainer.evaluate(tau_override=RL_EVAL_TAU)
    best_result = dict(output.best_result)
    if RL_PHASE == "training":
        best_result["execution_time"] = output.total_execution_time
    else:
        eval_runs = max(1, len(output.episode_results))
        best_result["execution_time"] = output.total_execution_time / eval_runs
    best_result["training_progress"] = list(output.episode_results)
    return best_result


def execute_single_run(
    dataset_name,
    algorithm_name,
    run_idx,
    checkpoint_state=None,
    public_run_id=None,
    seed_run_idx=None,
):
    spec = ALGORITHM_BY_NAME[algorithm_name]
    effective_run_id = public_run_id if public_run_id is not None else run_idx
    seed_index = seed_run_idx if seed_run_idx is not None else effective_run_id
    run_seed = stabilize_seed(dataset_name, seed_index)

    random.seed(run_seed)
    np.random.seed(run_seed % (2**32 - 1))

    dataset = MarineDataset(dataset_name)
    progress_callback = None
    episode_start_callback = None
    q_table_name = None
    if spec["runner"] in {"qlearning", "sarsa"}:
        q_table_name = get_full_q_table_name(dataset, spec)

    if RL_PHASE == "training" and checkpoint_state is not None and spec["runner"] in {"qlearning", "sarsa"}:

        def episode_start_callback(seed, episode):
            print(
                f"[TRAIN] dataset={dataset_name} | run={run_idx}/{get_num_runs()} | "
                f"seed={seed}/{RL_TRAIN_SEEDS} | episode={episode}/{RL_EPISODES}"
            )

        def progress_callback(event):
            print(
                f"[DONE] dataset={dataset_name} | run={run_idx} | seed={event['seed']} | "
                f"episode={event['episode']} | cost={event['episode_result']['final_cost']:.2f} | "
                f"tau={event['episode_result'].get('tau', event['episode_result'].get('epsilon', 0.0)):.4f}"
            )
            update_checkpoint_after_episode(
                algorithm_name,
                q_table_name,
                checkpoint_state,
                dataset_name,
                run_idx,
                event,
            )

    if spec["runner"] == "qlearning":
        result = _run_qlearning_algorithm(
            dataset_name,
            dataset,
            run_idx,
            run_seed,
            q_table_name,
            algorithm_class=spec.get("class"),
            checkpoint_state=checkpoint_state,
            progress_callback=progress_callback,
            episode_start_callback=episode_start_callback,
        )
    elif spec["runner"] == "sarsa":
        result = _run_sarsa_algorithm(
            dataset_name,
            dataset,
            run_idx,
            run_seed,
            q_table_name,
            checkpoint_state=checkpoint_state,
            progress_callback=progress_callback,
            episode_start_callback=episode_start_callback,
        )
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

    return {
        "dataset_name": dataset_name,
        "algorithm": algorithm_name,
        "run_id": effective_run_id,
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
            "training_progress": result.get("training_progress") or [],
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
    run_count = len(run_results)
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
        f"{algorithm_name} summary over {run_count} runs: "
        f"best={best_run['result']['final_cost']:.2f} | "
        f"mean={mean_cost:.2f} | "
        f"feasible_runs={feasible_run_count}/{run_count}"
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
    write_comparison_summary_csv(str(summary_path), summary_rows)


def run_dataset_sequential(dataset_name, dataset, run_output_dir, master_csv_path, run_id_offset=0):
    num_runs = get_num_runs()
    algorithm_runs = {spec["name"]: [] for spec in ALGORITHM_SPECS}

    for spec in ALGORITHM_SPECS:
        algorithm_name = spec["name"]
        print(f"Running {algorithm_name}...")
        checkpoint_state = None
        q_table_name = None
        if RL_PHASE == "training" and RL_RESUME_TRAINING and spec["runner"] in {"qlearning", "sarsa"}:
            q_table_name = get_full_q_table_name(dataset, spec)
            family_datasets = [
                item for item in get_target_datasets()
                if get_full_q_table_name(item, spec) == q_table_name
            ]
            checkpoint_state = initialize_checkpoint_state(
                algorithm_name,
                q_table_name,
                family_datasets,
                num_runs,
            )
            print_training_plan_summary(
                algorithm_name,
                q_table_name,
                family_datasets,
                num_runs,
                checkpoint_state,
            )

        for run_idx in range(1, num_runs + 1):
            public_run_idx = run_id_offset + run_idx
            run_seed = stabilize_seed(dataset_name, public_run_idx)
            print(f"  Run {run_idx}/{num_runs} | seed={run_seed}")

            cached_run = None
            if checkpoint_state is not None and RL_RESUME_MODE == "strict":
                cached_run = get_completed_run_data(checkpoint_state, dataset_name, run_idx)
                if cached_run is not None and is_run_fully_completed(checkpoint_state, dataset_name, run_idx):
                    print(f"[RESUME] dataset={dataset_name} | run={run_idx} loaded from completed-run checkpoint cache")
                    run_data = cached_run
                elif is_run_fully_completed(checkpoint_state, dataset_name, run_idx):
                    partial_state = get_partial_run_state(checkpoint_state, dataset_name, run_idx)
                    if partial_state is None:
                        raise ValueError(
                            f"Checkpoint marks {dataset_name} run {run_idx} complete but no partial state is available."
                        )
                    print(f"[RESUME] dataset={dataset_name} | run={run_idx} rebuilt from partial checkpoint state")
                    run_data = rebuild_run_data_from_partial_state(
                        dataset_name,
                        algorithm_name,
                        run_idx,
                        dataset,
                        partial_state,
                    )
                    finalize_checkpoint_run(
                        algorithm_name,
                        q_table_name,
                        checkpoint_state,
                        dataset_name,
                        run_idx,
                        run_data,
                    )
                else:
                    skipped_units = sum(
                        1
                        for seed in range(1, RL_TRAIN_SEEDS + 1)
                        for episode in range(1, RL_EPISODES + 1)
                        if checkpoint_should_skip_unit(checkpoint_state, dataset_name, run_idx, seed, episode)
                    )
                    if skipped_units:
                        print(
                            f"[RESUME] dataset={dataset_name} | run={run_idx} | "
                            f"skipping {skipped_units}/{RL_TRAIN_SEEDS * RL_EPISODES} completed seed-episode units"
                        )
                    run_data = execute_single_run(
                        dataset_name,
                        algorithm_name,
                        run_idx,
                        checkpoint_state=checkpoint_state,
                        public_run_id=public_run_idx,
                        seed_run_idx=public_run_idx,
                    )
                    finalize_checkpoint_run(
                        algorithm_name,
                        q_table_name,
                        checkpoint_state,
                        dataset_name,
                        run_idx,
                        run_data,
                    )
            else:
                run_data = execute_single_run(
                    dataset_name,
                    algorithm_name,
                    run_idx,
                    public_run_id=public_run_idx,
                    seed_run_idx=public_run_idx,
                )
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


def run_dataset_parallel_by_seed(dataset_name, dataset, run_output_dir, master_csv_path, run_id_offset=0):
    import concurrent.futures
    num_runs = get_num_runs()
    algorithm_runs = {spec["name"]: [] for spec in ALGORITHM_SPECS}
    max_workers = max(1, PARALLEL_WORKERS)
    heartbeat_sec = max(5, int(os.environ.get("MAIN_PARALLEL_HEARTBEAT_SEC", "20")))

    print(f"Running in parallel_by_seed mode with {max_workers} workers")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for run_idx in range(1, num_runs + 1):
            public_run_idx = run_id_offset + run_idx
            for spec in ALGORITHM_SPECS:
                future = executor.submit(
                    execute_single_run,
                    dataset_name,
                    spec["name"],
                    run_idx,
                    None,
                    public_run_idx,
                    public_run_idx,
                )
                future_map[future] = (run_idx, spec["name"])

        pending = set(future_map.keys())
        total_tasks = len(pending)
        completed_tasks = 0

        while pending:
            done, pending = concurrent.futures.wait(
                pending,
                timeout=heartbeat_sec,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                print(f"  [parallel] progress: {completed_tasks}/{total_tasks} done | pending={len(pending)}")
                continue

            for future in done:
                run_idx, algorithm_name = future_map[future]
                try:
                    run_data = future.result()
                except Exception as exc:
                    print(
                        f"  [parallel][error] Run {run_idx}/{num_runs} - {algorithm_name} failed: {exc}"
                    )
                    raise

                completed_tasks += 1
                print(
                    f"  Run {run_idx}/{num_runs} - {algorithm_name} done | "
                    f"cost={run_data['result']['final_cost']:.2f} | "
                    f"time={run_data['result']['execution_time']:.2f}s | "
                    f"progress={completed_tasks}/{total_tasks}"
                )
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


def validate_run_mode():
    if RUN_MODE not in VALID_RUN_MODES:
        valid_modes_txt = ", ".join(sorted(VALID_RUN_MODES))
        raise ValueError(
            f"Unsupported MAIN_RUN_MODE='{RUN_MODE}'. "
            f"Expected one of: {valid_modes_txt}"
        )
    if RL_PHASE not in VALID_RL_PHASES:
        valid_phases_txt = ", ".join(sorted(VALID_RL_PHASES))
        raise ValueError(
            f"Unsupported MAIN_RL_PHASE='{RL_PHASE}'. "
            f"Expected one of: {valid_phases_txt}"
        )
    if RL_RESUME_MODE not in VALID_RESUME_MODES:
        valid_resume_txt = ", ".join(sorted(VALID_RESUME_MODES))
        raise ValueError(
            f"Unsupported MAIN_RESUME_MODE='{RL_RESUME_MODE}'. "
            f"Expected one of: {valid_resume_txt}"
        )


def main():
    global RL_PHASE
    if RL_PHASE == "all":
        print("MAIN_RL_PHASE=all -> running sequential phases: training then online")
        RL_PHASE = "training"
        main()
        RL_PHASE = "online"
        main()
        sys.exit(0)

    validate_run_mode()
    num_runs = get_num_runs()
    effective_run_mode = get_effective_run_mode()

    run_output_dir = create_run_output_dir(RESULTS_ROOT_DIR)
    master_csv_path = initialize_csv_file(run_output_dir / "all_runs.csv")
    comparison_summary_path = run_output_dir / "comparison_summary.csv"

    print_runtime_info()
    print("Marine Debris Collection - Comparative ALNS Study")
    print("=" * 60)
    print(f"Run mode: {RUN_MODE}")
    if effective_run_mode != RUN_MODE:
        print(f"Effective run mode: {effective_run_mode} (RL training with shared Q-tables requires sequential execution)")
    print(f"RL phase: {RL_PHASE}")
    print(f"Run output dir: {run_output_dir}")
    print(f"Runs per algorithm: {num_runs}")
    print(f"Classic attempts per seed: {CLASSIC_ATTEMPTS}")
    print(f"RL train seeds: {RL_TRAIN_SEEDS} | RL episodes: {RL_EPISODES} | RL train iterations: {RL_TRAIN_ITERATIONS}")
    if RL_PHASE in {"training", "all"}:
        print(f"RL resume: {'on' if RL_RESUME_TRAINING else 'off'} | mode={RL_RESUME_MODE}")
    if RL_PHASE in {"online", "all"}:
        print(f"RL eval seeds: {RL_EVAL_SEEDS}")
        print(f"RL eval iterations: {RL_EVAL_ITERATIONS}")
        print(f"RL eval tau: {RL_EVAL_TAU}")

    target_datasets = get_target_datasets()
    csv_files = order_datasets_for_run(target_datasets)
    if RL_PHASE in {"training", "all"}:
        family_groups = group_datasets_by_rl_family(csv_files)
        print(f"RL training families: {len(family_groups)}")
        for family_name, family_datasets in sorted(family_groups.items()):
            print(f"  {family_name}: {', '.join(family_datasets)}")

    comparison_rows = []
    all_run_data = []
    dataset_occurrence = {}

    for csv_file in csv_files:
        csv_path = Path(DATA_FILE) / csv_file
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        print("=" * 60)
        print(f"Running dataset: {csv_file}")
        dataset_occurrence[csv_file] = dataset_occurrence.get(csv_file, 0) + 1
        run_id_offset = (dataset_occurrence[csv_file] - 1) * num_runs

        dataset = MarineDataset(csv_file)
        print(
            f"Loaded {len(dataset.debris_indices)} debris points | "
            f"fleet_count={len(dataset.fleets)}"
        )

        if effective_run_mode == "parallel_by_seed":
            dataset_summaries, dataset_run_data = run_dataset_parallel_by_seed(
                csv_file,
                dataset,
                run_output_dir,
                master_csv_path,
                run_id_offset=run_id_offset,
            )
        else:
            dataset_summaries, dataset_run_data = run_dataset_sequential(
                csv_file,
                dataset,
                run_output_dir,
                master_csv_path,
                run_id_offset=run_id_offset,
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

