#!/usr/bin/env python3
"""Run one lightweight solve for each primary thesis algorithm."""

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.algorithms.adaptive import ALNS_ada
from src.algorithms.classic import ALNS
from src.algorithms.rl.q_assisted import ALNS_Q
from src.utils.data_loader import MarineDataset
from src.utils.fitness import solution_is_feasible
import config


def main() -> None:
    config.DATA_FILE = "benchmark_marine_debris/datasets"
    config.DISTANCE_MATRIX_FILE = "benchmark_marine_debris/distance"
    dataset = MarineDataset("test/50_clustered_outliers/marine_debris_50_clustered_outliers_01.csv")
    algorithms = [
        ("ALNS", ALNS),
        ("ALNS-Ada", ALNS_ada),
        ("ALNS-Q", ALNS_Q),
    ]

    for name, algorithm_class in algorithms:
        result = algorithm_class(dataset).solve(iterations=1)
        feasible = solution_is_feasible(result["final_routes"], dataset)
        print(f"{name}: feasible={feasible}, cost={result['final_cost']:.2f}")
        if not feasible:
            raise RuntimeError(f"{name} did not return a feasible smoke-test solution.")


if __name__ == "__main__":
    main()


