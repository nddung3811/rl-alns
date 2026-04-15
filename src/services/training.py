"""Training services for RL-based ALNS variants."""

from __future__ import annotations

import os
import random
import re
import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional, Type

import numpy as np

from src.algorithms.q_learning import ALNS_Q, QLearningOperatorSelector
from src.algorithms.sarsa import ALNS_SARSA, SARSAOperatorSelector

logger = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    """Result from a single training episode."""

    seed: int
    episode: int
    final_cost: float
    execution_time: float
    epsilon: float
    q_table_path: str
    diagnostics_files: dict[str, str]


@dataclass
class TrainingResult:
    """Complete training results across all episodes."""

    best_result: dict[str, Any]
    episode_results: list[dict[str, Any]]
    q_table_path: str
    selector: Any
    total_execution_time: float


class RLTrainer:
    """Base trainer for RL-based ALNS algorithms."""

    def __init__(
        self,
        dataset: Any,
        q_table_name: Optional[str] = None,
        seeds: int = 3,
        episodes: int = 5,
        iterations: int = 4000,
        base_seed: Optional[int] = None,
        selector_class: Type = QLearningOperatorSelector,
        algorithm_label: str = "q_learning",
        solver_class: Type = ALNS_Q,
    ) -> None:
        self.dataset = dataset
        self.q_table_name = q_table_name or self._infer_q_table_name(dataset)
        self.seeds = seeds
        self.episodes = episodes
        self.iterations = iterations
        self.base_seed = base_seed
        self.selector_class = selector_class
        self.algorithm_label = algorithm_label
        self.solver_class = solver_class
        self.q_table_path_base = f"q_table_{self.q_table_name}.npz"
        logger.info("Initialized %s trainer for %s", algorithm_label, self.q_table_name)

    def _infer_q_table_name(self, dataset: Any) -> str:
        csv_filename = getattr(dataset, "csv_filename", "")
        base_name = os.path.splitext(os.path.basename(csv_filename))[0]
        if base_name.startswith("marine_debris_"):
            base_name = base_name[len("marine_debris_"):]
        base_name = re.sub(r"_\d{2}$", "", base_name)
        if not base_name:
            raise ValueError(
                "Cannot infer q_table_name from dataset. Please provide q_table_name explicitly."
            )
        return base_name

    @staticmethod
    def _set_seeds(combined_seed: int) -> None:
        random.seed(combined_seed)
        np.random.seed(combined_seed % (2**32 - 1))

    def train(
        self,
        selector: Optional[Any] = None,
        save_q_table: bool = True,
        diagnostics_label: Optional[str] = None,
    ) -> TrainingResult:
        bootstrap_alns = self.solver_class(self.dataset)

        if selector is None:
            selector = self.selector_class(
                n_destroy=len(bootstrap_alns.destroy_ops),
                n_repair=len(bootstrap_alns.repair_ops),
                n_strength=len(bootstrap_alns.destroy_strength),
                n_states=bootstrap_alns.n_states,
            )
            selector.load(self.q_table_path_base)
            logger.info("Loaded Q-table: %s", self.q_table_path_base)

        best_result = None
        episode_results: list[dict[str, Any]] = []
        total_execution_time = 0.0

        for seed in range(1, self.seeds + 1):
            for episode in range(1, self.episodes + 1):
                if self.base_seed is not None:
                    combined_seed = int(self.base_seed) + seed * 1009 + episode * 9176
                    self._set_seeds(combined_seed)

                alns = self.solver_class(
                    dataset=self.dataset,
                    selector=selector,
                    episode=episode,
                )
                result = alns.solve(
                    iterations=self.iterations,
                    diagnostics_label=diagnostics_label or getattr(self.dataset, "csv_filename", "dataset"),
                )

                if save_q_table:
                    selector.save(self.q_table_path_base)
                    selector.save(self.q_table_path_base.replace(".npz", f"_run{seed}.npz"))

                episode_result = {
                    "seed": seed,
                    "episode": episode,
                    "final_cost": result["final_cost"],
                    "execution_time": result["execution_time"],
                    "epsilon": selector.epsilon,
                    "q_table_path": self.q_table_path_base,
                    "diagnostics_files": result.get("diagnostics_files", {}),
                }
                episode_results.append(episode_result)
                total_execution_time += result["execution_time"]

                if best_result is None or result["final_cost"] < best_result["final_cost"]:
                    best_result = deepcopy(result)
                    best_result["episode"] = episode
                    best_result["seed"] = seed

                logger.info(
                    "%s | seed %s/%s | episode %s/%s | best=%.2f | epsilon=%.4f",
                    self.algorithm_label,
                    seed,
                    self.seeds,
                    episode,
                    self.episodes,
                    result["final_cost"],
                    selector.epsilon,
                )

        return TrainingResult(
            best_result=best_result,
            episode_results=episode_results,
            q_table_path=self.q_table_path_base,
            selector=selector,
            total_execution_time=total_execution_time,
        )


class QLearningTrainer(RLTrainer):
    """Trainer for Q-Learning based ALNS."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("selector_class", QLearningOperatorSelector)
        kwargs.setdefault("algorithm_label", "q_learning")
        kwargs.setdefault("solver_class", ALNS_Q)
        super().__init__(*args, **kwargs)


class SarsaTrainer(RLTrainer):
    """Trainer for SARSA-based ALNS."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("selector_class", SARSAOperatorSelector)
        kwargs.setdefault("algorithm_label", "sarsa")
        kwargs.setdefault("solver_class", ALNS_SARSA)
        super().__init__(*args, **kwargs)

