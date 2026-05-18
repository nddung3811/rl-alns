"""Training services for RL-based ALNS variants."""

from __future__ import annotations

import os
import random
import re
import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type

import numpy as np

import config
from src.algorithms.q_learning import ALNS_Q, QLearningOperatorSelector
from src.algorithms.sarsa import ALNS_SARSA, SARSAOperatorSelector

logger = logging.getLogger(__name__)
RL_ARTIFACT_TAG = os.environ.get("MAIN_RL_TAG", "").strip()


@dataclass
class EpisodeResult:
    """Result from a single training episode."""

    seed: int
    episode: int
    final_cost: float
    execution_time: float
    tau: float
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
    """Unified trainer for RL-based ALNS algorithms."""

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
        if RL_ARTIFACT_TAG:
            safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", RL_ARTIFACT_TAG).strip("_")
            if safe_tag:
                base_name = f"{base_name}_{safe_tag}"
        if not base_name:
            raise ValueError(
                "Cannot infer q_table_name from dataset. Please provide q_table_name explicitly."
            )
        return base_name

    @staticmethod
    def _set_seeds(combined_seed: int) -> None:
        random.seed(combined_seed)
        np.random.seed(combined_seed % (2**32 - 1))

    @staticmethod
    def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
        """Keep only serializable fields needed for resume/final reporting."""
        return {
            "initial_solution": [],
            "final_solution": [],
            "initial_cost": result["initial_cost"],
            "final_cost": result["final_cost"],
            "final_routes": result.get("final_routes") or [],
            "execution_time": result["execution_time"],
            "diagnostics_files": result.get("diagnostics_files", {}),
            "cost_history": result.get("cost_history", []),
        }

    def _print_training_header(self, bootstrap_alns: Any, selector: Any, save_q_table: bool) -> None:
        dataset_name = getattr(self.dataset, "csv_filename", "dataset")
        actions = getattr(bootstrap_alns, "actions", [])
        print("[RL-TRAIN-CONFIG]")
        print(f"  dataset: {dataset_name}")
        print(f"  algorithm: {self.algorithm_label} | solver: {self.solver_class.__name__}")
        print(f"  q_table: {self.q_table_path_base} | save={save_q_table}")
        print(f"  seeds={self.seeds} | episodes={self.episodes} | iterations/episode={self.iterations}")
        print(f"  state_count={getattr(bootstrap_alns, 'n_states', 'NA')} | action_count={len(actions)}")
        print(
            "  selector: "
            f"alpha={getattr(selector, 'alpha', 'NA')} | "
            f"gamma={getattr(selector, 'gamma', 'NA')} | "
            f"lambda={getattr(selector, 'eligibility_lambda', 'NA')} | "
            f"tau_start={getattr(selector, 'tau_start', getattr(selector, 'softmax_tau', 'NA'))} | "
            f"tau_min={getattr(selector, 'tau_min', getattr(selector, 'softmax_tau_min', 'NA'))}"
        )
        print(
            "  bridge: "
            f"soft_steps={config.ALNS_Q_CONFIG.get('soft_infeasible_max_steps')} | "
            f"soft_tw={config.ALNS_Q_CONFIG.get('soft_infeasible_tw_hours')} | "
            f"soft_over={config.ALNS_Q_CONFIG.get('soft_infeasible_overload_ratio')} | "
            f"strategic_tw={config.ALNS_Q_CONFIG.get('strategic_infeasible_tw_hours')} | "
            f"strategic_over={config.ALNS_Q_CONFIG.get('strategic_infeasible_overload_ratio')} | "
            f"accept_prob={config.ALNS_Q_CONFIG.get('strategic_bridge_accept_prob')}"
        )
    def train(
        self,
        selector: Optional[Any] = None,
        save_q_table: bool = True,
        diagnostics_label: Optional[str] = None,
        should_skip: Optional[Callable[[int, int], bool]] = None,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
        initial_state: Optional[dict[str, Any]] = None,
        episode_start_callback: Optional[Callable[[int, int], None]] = None,
    ) -> TrainingResult:
        bootstrap_alns = self.solver_class(self.dataset)

        if selector is None:
            selector = self.selector_class(
                n_states=bootstrap_alns.n_states,
                n_actions=bootstrap_alns.n_actions,
            )
            loaded = selector.load(self.q_table_path_base)
            if loaded:
                logger.info("Loaded Q-table: %s", self.q_table_path_base)
            else:
                logger.info("Starting with fresh Q-table: %s", self.q_table_path_base)

        self._print_training_header(bootstrap_alns, selector, save_q_table)

        initial_state = initial_state or {}
        best_result = deepcopy(initial_state.get("best_result"))
        episode_results: list[dict[str, Any]] = deepcopy(initial_state.get("episode_results", []))
        total_execution_time = float(initial_state.get("total_execution_time", 0.0))

        for seed in range(1, self.seeds + 1):
            for episode in range(1, self.episodes + 1):
                if should_skip is not None and should_skip(seed, episode):
                    logger.info(
                        "%s | skipping completed seed %s episode %s",
                        self.algorithm_label,
                        seed,
                        episode,
                    )
                    continue

                if episode_start_callback is not None:
                    episode_start_callback(seed, episode)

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
                    q_autosave_path=self.q_table_path_base if save_q_table else None,
                    q_autosave_every=int(os.environ.get("MAIN_RL_AUTOSAVE_EVERY", "1000")),
                )

                if save_q_table:
                    selector.save(self.q_table_path_base)
                    selector.save(self.q_table_path_base.replace(".npz", f"_run{seed}.npz"))

                episode_result = {
                    "seed": seed,
                    "episode": episode,
                    "final_cost": result["final_cost"],
                    "execution_time": result["execution_time"],
                    "tau": selector.softmax_tau,
                    "q_table_path": self.q_table_path_base,
                    "diagnostics_files": result.get("diagnostics_files", {}),
                }
                episode_results.append(episode_result)
                total_execution_time += result["execution_time"]

                compact_result = self._compact_result(result)
                if best_result is None or result["final_cost"] < best_result["final_cost"]:
                    best_result = compact_result
                    best_result["episode"] = episode
                    best_result["seed"] = seed

                if progress_callback is not None:
                    progress_callback({
                        "seed": seed,
                        "episode": episode,
                        "episode_result": deepcopy(episode_result),
                        "best_result": deepcopy(best_result),
                        "episode_results": deepcopy(episode_results),
                        "total_execution_time": total_execution_time,
                    })

                logger.info(
                    "%s | seed %s/%s | episode %s/%s | best=%.2f | tau=%.4f",
                    self.algorithm_label,
                    seed,
                    self.seeds,
                    episode,
                    self.episodes,
                    result["final_cost"],
                    selector.softmax_tau,
                )

        if best_result is None:
            raise ValueError("No training episodes were executed. Check resume checkpoint compatibility.")

        return TrainingResult(
            best_result=best_result,
            episode_results=episode_results,
            q_table_path=self.q_table_path_base,
            selector=selector,
            total_execution_time=total_execution_time,
        )

    def evaluate(
        self,
        selector: Optional[Any] = None,
        diagnostics_label: Optional[str] = None,
        tau_override: float = 0.01,
    ) -> TrainingResult:
        """Evaluate a fixed policy without updating the Q-table."""

        bootstrap_alns = self.solver_class(self.dataset)
        is_online_eval = bool(getattr(self.solver_class, "online_evaluation", False))
        if selector is None and not is_online_eval and not os.path.exists(self.q_table_path_base):
            raise ValueError(
                f"Q-table not found for evaluation: {self.q_table_path_base}. "
                "Please train before testing."
            )

        if selector is None:
            selector = self.selector_class(
                n_states=bootstrap_alns.n_states,
                n_actions=bootstrap_alns.n_actions,
            )
            if (not is_online_eval) and os.path.exists(self.q_table_path_base) and hasattr(selector, "load"):
                loaded = selector.load(self.q_table_path_base)
                if loaded:
                    logger.info("Loaded Q-table for evaluation: %s", self.q_table_path_base)
                else:
                    logger.warning("Ignoring incompatible Q-table shape: %s", self.q_table_path_base)
            elif not is_online_eval:
                logger.info("Starting online evaluation with fresh Q-table: %s", self.q_table_path_base)

        best_result = None
        episode_results: list[dict[str, Any]] = []
        total_execution_time = 0.0

        for seed in range(1, self.seeds + 1):
            if self.base_seed is not None:
                combined_seed = int(self.base_seed) + seed * 1009
                self._set_seeds(combined_seed)

            alns = self.solver_class(
                dataset=self.dataset,
                selector=selector,
                episode=1,
            )
            current_tau_override = None if is_online_eval else tau_override
            result = alns.solve(
                iterations=self.iterations,
                diagnostics_label=diagnostics_label or getattr(self.dataset, "csv_filename", "dataset"),
                learn=is_online_eval,
                selection_tau_override=current_tau_override,
            )

            episode_result = {
                "seed": seed,
                "episode": 1,
                "final_cost": result["final_cost"],
                "execution_time": result["execution_time"],
                "tau": tau_override,
                "q_table_path": self.q_table_path_base,
                "diagnostics_files": result.get("diagnostics_files", {}),
            }
            episode_results.append(episode_result)
            total_execution_time += result["execution_time"]

            if best_result is None or result["final_cost"] < best_result["final_cost"]:
                best_result = deepcopy(result)
                best_result["episode"] = 1
                best_result["seed"] = seed

        if is_online_eval and hasattr(selector, "save"):
            patch_path = self.q_table_path_base.replace(".npz", "_patch1.npz")
            selector.save(patch_path)

        return TrainingResult(
            best_result=best_result,
            episode_results=episode_results,
            q_table_path=self.q_table_path_base,
            selector=selector,
            total_execution_time=total_execution_time,
        )


class QLearningTrainer(RLTrainer):
    """Backward-compatible alias for RLTrainer with Q-learning defaults."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("selector_class", QLearningOperatorSelector)
        kwargs.setdefault("algorithm_label", "q_learning")
        kwargs.setdefault("solver_class", ALNS_Q)
        super().__init__(*args, **kwargs)


class SarsaTrainer(RLTrainer):
    """Backward-compatible alias for RLTrainer with SARSA defaults."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("selector_class", SARSAOperatorSelector)
        kwargs.setdefault("algorithm_label", "sarsa")
        kwargs.setdefault("solver_class", ALNS_SARSA)
        super().__init__(*args, **kwargs)
