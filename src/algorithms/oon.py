"""Paper-style online Q-learning ALNS variant.

This module keeps the RL design intentionally compact:
state is small, action is a destroy/repair pair, and the Q-table is updated
online during the ALNS search. It is meant to be easy to explain and benchmark
without changing the existing Q-learning/SARSA implementations.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from .destroy import (
    distance_cluster_removal,
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    temporal_outlier_removal,
    update_neighbor_graph,
    worst_removal,
)
from .evaluation import evaluate_solution
from .repair import greedy_insert, regret_insert, smart_regret_insert


@dataclass(frozen=True)
class OnlineQConfig:
    """Hyperparameters for the paper-style online Q-ALNS."""

    episodes: int = 50
    steps_per_episode: int = 400
    warmup_fraction: float = 0.10
    alpha: float = 0.20
    gamma: float = 0.20
    epsilon_start: float = 0.80
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.99985
    q_init: float = 0.0
    q_noise: float = 1e-3
    # Destroy sizes
    structural_max_fraction: float = 0.25
    random_max_q: int = 5
    # Perturbation
    mild_perturb_range: tuple[float, float] = (0.20, 0.35)
    strong_perturb_range: tuple[float, float] = (0.40, 0.60)
    strong_perturb_probability: float = 0.30
    # SA cooling
    initial_temperature: float = 4000.0
    cooling_rate: float = 0.9995
    restart_temperature_floor: float = 100.0
    # Stagnation
    stagnation_threshold_early: int = 500
    stagnation_threshold_late: int = 1000
    # Elite pool
    elite_size: int = 5
    min_destroy_nodes: int = 1


class OnlineQLearningSelector:
    """Small tabular Q-learning selector with epsilon-greedy action choice."""

    def __init__(
        self,
        n_states: int = 6,
        n_actions: int = 12,
        alpha: float = 0.20,
        gamma: float = 0.40,
        epsilon_start: float = 0.80,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        q_init: float = 0.0,
        q_noise: float = 1e-3,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_init = q_init
        self.q_noise = q_noise
        self.Q = self._initial_q_table()

    def _initial_q_table(self) -> np.ndarray:
        noise = np.random.uniform(
            low=-self.q_noise,
            high=self.q_noise,
            size=(self.n_states, self.n_actions),
        )
        return np.full((self.n_states, self.n_actions), self.q_init, dtype=float) + noise

    def save(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(
            path,
            Q=self.Q,
            epsilon=np.array([self.epsilon], dtype=float),
        )

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        if "Q" not in data or data["Q"].shape != self.Q.shape:
            return False
        self.Q = data["Q"].copy()
        if "epsilon" in data:
            self.epsilon = max(self.epsilon_min, float(np.asarray(data["epsilon"]).reshape(-1)[0]))
        return True

    def random_action(self) -> dict[str, Any]:
        action_id = random.randrange(self.n_actions)
        return {
            "action_id": action_id,
            "mode": "warmup_random",
        }

    def select_action(self, state: int) -> dict[str, Any]:
        q_values = self.Q[state]
        if random.random() < self.epsilon:
            action_id = random.randrange(self.n_actions)
            mode = "epsilon_random"
        else:
            best_actions = np.flatnonzero(q_values == np.max(q_values))
            action_id = int(np.random.choice(best_actions))
            mode = "epsilon_greedy"
        return {
            "action_id": action_id,
            "mode": mode,
            "q_value": float(self.Q[state, action_id]),
        }

    def update(self, state: int, action_id: int, reward: float, next_state: int) -> dict[str, float]:
        old_q = float(self.Q[state, action_id])
        best_next = float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - old_q
        self.Q[state, action_id] = old_q + self.alpha * td_error
        return {
            "old_q": old_q,
            "best_next": best_next,
            "td_target": float(td_target),
            "td_error": float(td_error),
            "new_q": float(self.Q[state, action_id]),
        }

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class ALNS_Q_OnlinePaper(BaseALNS):
    """Online Q-learning ALNS close to the paper-style learning loop."""

    n_states = 6
    online_evaluation = True
    destroy_strength = [1.0]  # Dummy for compatibility with generic trainer

    def __init__(
        self,
        dataset: Any,
        selector: OnlineQLearningSelector | None = None,
        q_config: OnlineQConfig | None = None,
        episode: int = 1,
        **kwargs: Any,
    ) -> None:
        self.q_config = q_config or OnlineQConfig()
        super().__init__(dataset=dataset, elite_size=self.q_config.elite_size)
        # Discrete destroy variants
        self.destroy_ops = ["neighbor_small", "neighbor_large", "shaw", "distance_cluster", "temporal_outlier"]
        self.repair_ops = [greedy_insert, regret_insert]
        self.n_actions = len(self.destroy_ops) * len(self.repair_ops)
        if selector is None or not isinstance(selector, OnlineQLearningSelector):
            self.selector = OnlineQLearningSelector(
                n_states=self.n_states,
                n_actions=self.n_actions,
                alpha=self.q_config.alpha,
                gamma=self.q_config.gamma,
                epsilon_start=self.q_config.epsilon_start,
                epsilon_min=self.q_config.epsilon_min,
                epsilon_decay=self.q_config.epsilon_decay,
                q_init=self.q_config.q_init,
                q_noise=self.q_config.q_noise,
            )
        else:
            self.selector = selector

    @property
    def q_table(self) -> dict[int, dict[int, float]]:
        return {
            state: {action: float(value) for action, value in enumerate(self.selector.Q[state])}
            for state in range(self.selector.Q.shape[0])
        }

    def initial_solution(self) -> Any:
        return construct_initial_solution(self.dataset, evaluate_solution)

    def decode_action(self, action_id: int) -> tuple[int, int]:
        destroy_idx = action_id // len(self.repair_ops)
        repair_idx = action_id % len(self.repair_ops)
        return destroy_idx, repair_idx

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _feasibility_bin(self, solution: Any) -> int:
        report = route_constraint_report(solution.routes, self.dataset)
        vessels = report["vessels"]
        max_util = 0.0
        total_tw_violation = 0.0

        if vessels:
            max_util = max(v["capacity_utilization_pct"] for v in vessels)
            total_tw_violation = sum(v["time_window_violation"] for v in vessels)

        if (
            not report["duplicate_nodes"]
            and not report["missing_nodes"]
            and not report["extra_nodes"]
            and total_tw_violation <= 1e-9
            and max_util <= 100.0
        ):
            return 0
        elif (
            len(report["duplicate_nodes"]) <= 1
            and len(report["missing_nodes"]) <= 1
            and len(report["extra_nodes"]) <= 1
            and total_tw_violation <= 1.0
            and max_util <= 105.0
        ):
            return 1
        return 2

    def _state(self, feasibility_bin: int, stagnation_steps: int, total_steps: int) -> int:
        """6 states = feasibility(3) x stagnation(2)."""
        mid = total_steps // 2
        threshold = self.q_config.stagnation_threshold_early if stagnation_steps < mid else self.q_config.stagnation_threshold_late
        stagnation_bin = 1 if stagnation_steps >= threshold else 0
        return int(feasibility_bin * 2 + stagnation_bin)

    # ------------------------------------------------------------------
    # Destroy helpers
    # ------------------------------------------------------------------

    def _structural_destroy_count(self, solution: Any) -> int:
        """Random q in [2, max(3, 0.15*N)] for structural operators."""
        n_nodes = len(solution.all_nodes())
        if n_nodes <= 0:
            return 0
        max_q = max(3, int(self.q_config.structural_max_fraction * n_nodes))
        return random.randint(min(2, n_nodes), min(n_nodes, max_q))

    def _random_destroy_count(self, solution: Any) -> int:
        """Capped q in [1, random_max_q] for fine-tuning."""
        n_nodes = len(solution.all_nodes())
        if n_nodes <= 0:
            return 0
        return random.randint(1, min(n_nodes, self.q_config.random_max_q))

    def _apply_destroy(self, op_name: str, solution: Any, q: int, best_cost: float) -> list[int]:
        if q <= 0:
            return []
        if op_name == "random":
            return random_removal(solution, q)
        if op_name == "worst":
            return worst_removal(solution, self.dataset, evaluate_solution, q)
        if op_name == "shaw":
            return shaw_removal(solution, self.dataset, q, self.relatedness_matrix)
        if op_name == "neighbor_graph":
            return neighbor_graph_removal(solution, self.dataset, self.neighbor_graph, q, best_cost)
        if op_name == "distance_cluster":
            return distance_cluster_removal(solution, self.dataset, q)
        if op_name == "temporal_outlier":
            return temporal_outlier_removal(solution, self.dataset, q)
        raise ValueError(f"Unknown destroy operator: {op_name}")

    # ------------------------------------------------------------------
    # Reward (clean, no nerf)
    # ------------------------------------------------------------------

    @staticmethod
    def _ratio_improvement(old_cost: float, new_cost: float) -> float:
        if not math.isfinite(old_cost) or old_cost <= 0 or not math.isfinite(new_cost):
            return 0.0
        return max(0.0, (old_cost - new_cost) / old_cost)

    def _compute_reward(
        self,
        old_cost: float,
        candidate_cost: float,
        best_cost: float,
        candidate_feasible: bool,
        accepted: bool,
        **_: Any,
    ) -> float:
        improvement = self._ratio_improvement(old_cost, candidate_cost)

        # Infeasible → flat penalty
        if not candidate_feasible:
            return -2.0

        # Feasible outcomes
        if candidate_cost < best_cost:
            reward = 8.0
        elif candidate_cost < old_cost:
            reward = 3.0
        elif accepted:
            reward = 0.5
        else:
            reward = -0.5

        # Continuous improvement signal
        reward += 20.0 * improvement
        return float(reward)

    # ------------------------------------------------------------------
    # Perturbation for inter-episode restarts
    # ------------------------------------------------------------------

    def _perturb_solution(
        self,
        base_solution: Any,
        best_cost: float,
        force_strong: bool = False,
    ) -> tuple[Any, str, float, int]:
        solution = base_solution.copy()
        cfg = self.q_config
        if force_strong or random.random() < cfg.strong_perturb_probability:
            low, high = cfg.strong_perturb_range
            mode = "stagnation_strong" if force_strong else "strong"
        else:
            low, high = cfg.mild_perturb_range
            mode = "mild"

        strength = random.uniform(low, high)
        n_nodes = len(solution.all_nodes())
        q = min(n_nodes, max(cfg.min_destroy_nodes, int(round(strength * n_nodes))))
        if q > 0:
            destroy_name = random.choice(["shaw", "distance_cluster"])
            removed = self._apply_destroy(destroy_name, solution, q, best_cost)
            self._prepare_repair_context(base_solution, solution, removed, destroy_name)
            repair_op = random.choice(self.repair_ops)
            solution = repair_op(solution, self.dataset, evaluate_solution, removed)

        evaluate_solution(solution, self.dataset)
        return solution, mode, strength, q

    # ------------------------------------------------------------------
    # Main solve loop
    # ------------------------------------------------------------------

    def solve(
        self,
        iterations: int | None = None,
        episodes: int | None = None,
        steps_per_episode: int | None = None,
        warmup_steps: int | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        cfg = self.q_config
        if iterations is not None:
            episodes = max(1, int(iterations) // cfg.steps_per_episode)
            steps_per_episode = cfg.steps_per_episode
        episodes = int(episodes if episodes is not None else cfg.episodes)
        steps_per_episode = int(steps_per_episode if steps_per_episode is not None else cfg.steps_per_episode)
        total_steps = max(1, episodes * steps_per_episode)
        if warmup_steps is None:
            warmup_steps = int(round(cfg.warmup_fraction * total_steps))
        warmup_steps = max(0, min(total_steps, int(warmup_steps)))

        t0 = time.time()
        solution = self.initial_solution()
        evaluate_solution(solution, self.dataset)
        initial_solution = solution.copy()
        initial_cost = solution.cost

        best_feasible_solution = None
        best_feasible_cost = float("inf")
        best_iter = 0
        elite_pool: list[dict[str, Any]] = []
        cost_history: list[dict[str, Any]] = []

        if solution_is_feasible(solution.routes, self.dataset):
            best_feasible_solution = solution.copy()
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        temperature = cfg.initial_temperature
        state = self._state(self._feasibility_bin(solution), 0, total_steps)
        global_iter = 0
        perturbation_mode = "initial"

        for episode in range(episodes):
            if episode > 0:
                restart_base = best_feasible_solution or self._restart_from_elite(elite_pool) or solution
                solution, perturbation_mode, _, _ = self._perturb_solution(
                    restart_base, best_feasible_cost,
                )
                temperature = max(temperature, cfg.restart_temperature_floor)
                state = self._state(self._feasibility_bin(solution), global_iter - best_iter, total_steps)

            for step in range(steps_per_episode):
                old_cost = solution.cost
                current_state = state
                current_feasible = solution_is_feasible(solution.routes, self.dataset)
                stagnation_steps = global_iter - best_iter

                use_worst = False
                if stagnation_steps > 80:
                    p_escape = min(0.3, (stagnation_steps - 80) / 200.0)
                    if random.random() < p_escape:
                        use_worst = True

                if use_worst:
                    destroy_name = "worst"
                    repair_op = regret_insert
                    action_id = -1
                    use_rl = False
                    warmup = False
                    selection_mode = "escape_worst"
                else:
                    if math.isfinite(best_feasible_cost) and best_feasible_cost > 0:
                        gap = (solution.cost - best_feasible_cost) / best_feasible_cost
                    else:
                        gap = 1.0

                    random_prob = 0.01 if gap < 0.05 else 0.05

                    if random.random() < random_prob:
                        destroy_name = "random"
                        repair_op = random.choice(self.repair_ops)
                        action_id = -1
                        use_rl = False
                        warmup = False
                        selection_mode = "external_random"
                    else:
                        if global_iter < warmup_steps:
                            selection = self.selector.random_action()
                            warmup = True
                        else:
                            selection = self.selector.select_action(current_state)
                            warmup = False

                        action_id = selection["action_id"]
                        destroy_idx, repair_idx = self.decode_action(action_id)
                        destroy_name = self.destroy_ops[destroy_idx]
                        repair_op = self.repair_ops[repair_idx]
                        use_rl = True
                        selection_mode = selection["mode"]

                # Destroy mapping and discrete q selection
                candidate = solution.copy()
                if destroy_name == "neighbor_small":
                    actual_destroy = "neighbor_graph"
                    q = random.randint(3, 5)
                elif destroy_name == "neighbor_large":
                    actual_destroy = "neighbor_graph"
                    q = random.randint(7, 10)
                elif destroy_name == "shaw":
                    actual_destroy = "shaw"
                    q = random.randint(3, 6)
                elif destroy_name == "distance_cluster":
                    actual_destroy = "distance_cluster"
                    q = random.randint(3, 6)
                elif destroy_name == "temporal_outlier":
                    actual_destroy = "temporal_outlier"
                    q = random.randint(3, 7)
                elif destroy_name == "random":
                    actual_destroy = "random"
                    q = self._random_destroy_count(candidate)
                elif destroy_name == "worst":
                    actual_destroy = "worst"
                    q = self._structural_destroy_count(candidate)
                else:
                    actual_destroy = destroy_name
                    q = self._structural_destroy_count(candidate)

                removed = self._apply_destroy(actual_destroy, candidate, q, best_feasible_cost)
                self._prepare_repair_context(solution, candidate, removed, actual_destroy)
                candidate = repair_op(candidate, self.dataset, evaluate_solution, removed)
                evaluate_solution(candidate, self.dataset)

                candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)

                # Feasibility-aware accept
                if candidate_feasible and not current_feasible:
                    accepted = True  # Always accept feasibility recovery
                elif current_feasible and not candidate_feasible:
                    accepted = False  # Never degrade feasibility
                else:
                    accepted = self.accept(candidate.cost, solution.cost, max(temperature, 1e-9))

                if accepted:
                    solution = candidate

                improved_best = False
                if candidate_feasible:
                    self._store_elite(elite_pool, candidate)
                    if candidate.cost < best_feasible_cost:
                        best_feasible_solution = candidate.copy()
                        best_feasible_cost = candidate.cost
                        best_iter = global_iter
                        improved_best = True

                if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                    update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

                stagnation_steps = global_iter - best_iter
                reward = self._compute_reward(
                    old_cost=old_cost,
                    candidate_cost=candidate.cost,
                    best_cost=best_feasible_cost,
                    candidate_feasible=candidate_feasible,
                    accepted=accepted,
                )

                # Next state based on actual solution after accept/reject
                effective_feas_bin = self._feasibility_bin(solution)
                next_state = self._state(effective_feas_bin, stagnation_steps, total_steps)

                if use_rl:
                    update_info = self.selector.update(current_state, action_id, reward, next_state)
                    if not warmup:
                        self.selector.decay_epsilon()
                else:
                    update_info = {"td_error": 0.0}

                cost_history.append({
                    "episode": episode + 1,
                    "step": step,
                    "iteration": global_iter,
                    "state": current_state,
                    "next_state": next_state,
                    "action_id": action_id,
                    "destroy": destroy_name,
                    "repair": repair_op.__name__,
                    "q": q,
                    "epsilon": self.selector.epsilon,
                    "warmup": warmup,
                    "selection_mode": selection_mode,
                    "reward": reward,
                    "td_error": update_info["td_error"],
                    "accepted": accepted,
                    "candidate_feasible": candidate_feasible,
                    "improved_best": improved_best,
                    "old_cost": old_cost,
                    "candidate_cost": candidate.cost,
                    "cost": candidate.cost if candidate_feasible else float("inf"),
                    "best_cost": best_feasible_cost,
                    "stagnation_steps": stagnation_steps,
                    "temperature": temperature,
                })

                state = next_state
                temperature *= cfg.cooling_rate
                global_iter += 1

                # Elite-guided restart on stagnation
                current_stagnation = global_iter - best_iter
                stag_threshold = cfg.stagnation_threshold_early if global_iter < (total_steps // 2) else cfg.stagnation_threshold_late

                if current_stagnation > stag_threshold and elite_pool:
                    sorted_elite = sorted(elite_pool, key=lambda e: e["cost"])
                    top_k = min(3, len(sorted_elite))
                    chosen_elite = random.choice(sorted_elite[:top_k])
                    restart_base = chosen_elite["solution"].copy()
                    evaluate_solution(restart_base, self.dataset)

                    # Use structural destroy for restart perturbation
                    n_nodes = len(restart_base.all_nodes())
                    restart_q = max(2, int(0.20 * n_nodes))
                    restart_destroy = random.choice(["shaw", "neighbor_graph", "distance_cluster"])
                    removed = self._apply_destroy(restart_destroy, restart_base, restart_q, best_feasible_cost)
                    self._prepare_repair_context(chosen_elite["solution"], restart_base, removed, restart_destroy)
                    solution = smart_regret_insert(restart_base, self.dataset, evaluate_solution, removed)
                    evaluate_solution(solution, self.dataset)

                    best_iter = global_iter
                    temperature = max(temperature, cfg.restart_temperature_floor)
                    state = self._state(self._feasibility_bin(solution), 0, total_steps)

                    if solution_is_feasible(solution.routes, self.dataset):
                        self._store_elite(elite_pool, solution)
                        if solution.cost < best_feasible_cost:
                            best_feasible_solution = solution.copy()
                            best_feasible_cost = solution.cost

                if global_iter % 200 == 0:
                    print(
                        f"{global_iter} | ep={episode + 1} | best={best_feasible_cost:.2f} | "
                        f"{destroy_name} + {repair_op.__name__} | eps={self.selector.epsilon:.3f}"
                    )

        exec_time = time.time() - t0
        print("best feasible cost:", best_feasible_cost)

        if best_feasible_solution is None:
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "cost_history": cost_history,
            }

        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": cost_history,
        }


__all__ = ["ALNS_Q_OnlinePaper", "OnlineQLearningSelector", "OnlineQConfig"]
