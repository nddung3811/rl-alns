from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.plot_convergence import plot_comparative_convergence


RUN_SOURCES = {
    "ALNS": REPO_ROOT / "results" / "comparative_runs" / "run_20260419_224024" / "alns" / "per_run",
    "ALNS-Ada": REPO_ROOT / "results" / "comparative_runs" / "run_20260419_224024" / "alns_ada" / "per_run",
    "ALNS-Q": REPO_ROOT / "results" / "comparative_runs" / "run_20260420_233416" / "alns_q" / "per_run",
}

DATASETS = [
    "marine_debris_50_heterogeneous_01",
    "marine_debris_50_heterogeneous_02",
]

OUTPUT_DIR = REPO_ROOT / "results" / "comparative_runs" / "run_20260423_mixed_convergence"


def load_cost_history(cost_history_path: Path):
    df = pd.read_csv(cost_history_path)
    history = []
    for row in df.itertuples(index=False):
        best_cost = float(row.best_cost) if pd.notna(row.best_cost) else float("inf")
        cost = float(row.cost) if pd.notna(row.cost) else float("inf")
        history.append(
            {
                "iteration": float(row.iteration),
                "time_elapsed": float(row.time_elapsed),
                "cost": cost,
                "best_cost": best_cost,
            }
        )
    return history


def build_dataset_run_data(dataset_name: str):
    dataset_run_data = []
    for algorithm, base_dir in RUN_SOURCES.items():
        dataset_dir = base_dir / dataset_name
        for seed_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir() and p.name.startswith("seed_")):
            cost_history_path = seed_dir / "cost_history.csv"
            if not cost_history_path.exists():
                continue
            dataset_run_data.append(
                {
                    "algorithm": algorithm,
                    "result": {
                        "cost_history": load_cost_history(cost_history_path),
                    },
                }
            )
    return dataset_run_data


def main():
    sns.set_theme(style="darkgrid", context="paper")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_name in DATASETS:
        dataset_run_data = build_dataset_run_data(dataset_name)
        if not dataset_run_data:
            print(f"No runs found for {dataset_name}")
            continue
        plot_comparative_convergence(dataset_run_data, f"{dataset_name}.csv", OUTPUT_DIR)


if __name__ == "__main__":
    main()
