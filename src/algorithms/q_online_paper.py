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
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    update_neighbor_graph,
    worst_removal,
    temporal_outlier_removal,
)
from .evaluation import evaluate_solution
from .repair import (
    greedy_insert,
    structural_regret3_insert,
)


@dataclass(frozen=True)
class OnlineQConfig:
    """Hyperparameters for the paper-style online Q-ALNS."""

    episodes: int = 50
    steps_per_episode: int = 400
    warmup_fraction: float = 0.10
    alpha: float = 0.10
    gamma: float = 0.20
    softmax_tau: float = 1.3
    softmax_tau_min: float = 0.70
    softmax_tau_decay: float = 0.99995
    tau_boost_on_stagnation: float = 1.12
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
    initial_temperature: float = 1000.0
    cooling_rate: float = 0.9990
    restart_temperature_floor: float = 100.0
    # Stagnation
    stagnation_threshold_early: int = 500
    stagnation_threshold_late: int = 1000
    # Elite pool
    elite_size: int = 5
    min_destroy_nodes: int = 1


def count_node_route_changes(old_routes: list[list[int]], new_routes: list[list[int]]) -> int:
    old_mapping = {}
    for ri, route in enumerate(old_routes):
        for node in route:
            old_mapping[node] = ri

    new_mapping = {}
    for ri, route in enumerate(new_routes):
        for node in route:
            new_mapping[node] = ri

    return sum(
        1
        for node, old_ri in old_mapping.items()
        if node in new_mapping and new_mapping[node] != old_ri
    )





class OnlineQLearningSelector:
    """Small tabular Q-learning selector with Softmax action choice."""

    def __init__(
        self,
        n_states: int = 2,
        n_actions: int = 3,
        alpha: float = 0.10,
        gamma: float = 0.20,
        softmax_tau: float = 1.3,
        softmax_tau_min: float = 0.70,
        softmax_tau_decay: float = 0.99995,
        q_init: float = 0.0,
        q_noise: float = 1e-3,
        **kwargs: Any,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.softmax_tau = softmax_tau
        self.softmax_tau_min = softmax_tau_min
        self.softmax_tau_decay = softmax_tau_decay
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
            tau=np.array([self.softmax_tau], dtype=float),
        )

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        if "Q" not in data or data["Q"].shape != self.Q.shape:
            return False
        self.Q = data["Q"].copy()
        if "tau" in data:
            self.softmax_tau = float(np.asarray(data["tau"]).reshape(-1)[0])
        return True

    def random_action(self) -> dict[str, Any]:
        action_id = random.randrange(self.n_actions)
        return {
            "action_id": action_id,
            "mode": "warmup_random",
        }

    def select_action(self, state: int) -> dict[str, Any]:
        q_values = self.Q[state]
        
        # Softmax selection
        q_safe = q_values - np.max(q_values)  # For numerical stability
        exp_q = np.exp(q_safe / max(1e-5, self.softmax_tau))
        probs = exp_q / np.sum(exp_q)
        
        action_id = int(np.random.choice(self.n_actions, p=probs))
        
        return {
            "action_id": action_id,
            "mode": "softmax",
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
        self.softmax_tau = max(
            self.softmax_tau_min,
            self.softmax_tau * self.softmax_tau_decay,
        )

    def boost_tau(self, factor: float) -> None:
        self.softmax_tau = max(
            self.softmax_tau_min,
            self.softmax_tau * max(1.0, factor),
        )


class ALNS_Q_OnlinePaper(BaseALNS):
    """Online Q-learning ALNS close to the paper-style learning loop."""

    n_states = 2
    online_evaluation = True
    destroy_strength = [1.0]  # Dummy for compatibility with generic trainer
    selector_class = OnlineQLearningSelector
    destroy_ops = ["neighbor_graph", "worst", "shaw", "random", "temporal_outlier"]
    repair_ops = ["greedy_insert", "structural_regret3_insert"]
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
        self.action_space = [
            ("random", greedy_insert),
            ("shaw", greedy_insert),
            ("worst", greedy_insert),
            ("neighbor_graph", greedy_insert),
            ("temporal_outlier", greedy_insert),
            ("random", structural_regret3_insert),
            ("shaw", structural_regret3_insert),
            ("worst", structural_regret3_insert),
            ("neighbor_graph", structural_regret3_insert),
            ("temporal_outlier", structural_regret3_insert),
        ]
        self.n_actions = len(self.action_space)
        if selector is None or not isinstance(selector, OnlineQLearningSelector):
            self.selector = OnlineQLearningSelector(
                n_states=self.n_states,
                n_actions=self.n_actions,
                alpha=self.q_config.alpha,
                gamma=self.q_config.gamma,
                softmax_tau=self.q_config.softmax_tau,
                softmax_tau_min=self.q_config.softmax_tau_min,
                softmax_tau_decay=self.q_config.softmax_tau_decay,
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

    def decode_action(self, action_id: int) -> tuple[str, Any]:
        return self.action_space[action_id]

    # ------------------------------------------------------------------
    # Destroy helpers
    # ------------------------------------------------------------------

    def _apply_destroy(self, op_name: str, solution: Any, q: int, best_cost: float) -> list[int]:
        if q <= 0:
            return []
        if op_name == "random":
            return random_removal(solution, q)
        if op_name == "shaw":
            return shaw_removal(solution, self.dataset, q, self.relatedness_matrix)
        if op_name == "worst":
            return worst_removal(solution, self.dataset, evaluate_solution, q)
        if op_name == "neighbor_graph":
            return neighbor_graph_removal(solution, self.dataset, self.neighbor_graph, q, best_cost)
        if op_name == "temporal_outlier":
            return temporal_outlier_removal(
                solution,
                self.dataset,
                q=q
            )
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
        route_change_ratio: float,
        global_iter: int = 0,
    ) -> float:
        improved_best = (
            candidate_feasible
            and candidate_cost < best_cost
        )

        if improved_best:
            reward = 5.0
        elif candidate_feasible and candidate_cost < old_cost:
            reward = 1.0
        elif accepted and candidate_feasible:
            reward = 0.1
        else:
            reward = -1.0

        # Keep trajectory diversity to avoid policy collapse.
        if route_change_ratio >= 0.10:
            reward += 0.25
        elif route_change_ratio <= 0.02:
            reward -= 0.15

        return reward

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
        global_iter = 0
        current_state = 0
        stagnation_counter = 0
        recent_actions: list[int] = []


        for episode in range(episodes):
            if episode > 0:
                temperature = max(temperature, cfg.restart_temperature_floor)

            for step in range(steps_per_episode):
                old_cost = solution.cost
                old_routes = [r[:] for r in solution.routes]
                old_best_cost = best_feasible_cost
                # ------------------------------------------------------
                # RL Action Selection
                # ------------------------------------------------------
                use_rl = True
                warmup = False
                selection_mode = "unknown"

                if global_iter < warmup_steps:
                    selection = self.selector.random_action()
                    action_id = selection["action_id"]
                    warmup = True
                    selection_mode = selection["mode"]
                else:
                    selection = self.selector.select_action(current_state)
                    action_id = selection["action_id"]
                    warmup = False
                    selection_mode = selection["mode"]

                    # Anti-collapse guard: if one action dominates, force exploration.
                    if len(recent_actions) >= 40:
                        dominant = max(recent_actions.count(a) for a in set(recent_actions))
                        dominant_ratio = dominant / len(recent_actions)
                        if dominant_ratio >= 0.60 and random.random() < 0.35:
                            selection = self.selector.random_action()
                            action_id = selection["action_id"]
                            selection_mode = "anti_collapse_random"

                # Action Selection
                destroy_name, repair_op = self.decode_action(action_id)

                candidate = solution.copy()
                # Determination of removal size q
                n_points = self.dataset.n_points
                if destroy_name == "random":
                    max_q = min(n_points - 1, cfg.random_max_q)
                    q = random.randint(2, max(3, max_q))
                else:
                    max_q = int(n_points * cfg.structural_max_fraction)
                    q = random.randint(3, max(4, max_q))



                removed = self._apply_destroy(destroy_name, candidate, q, best_feasible_cost)
                original_routes = {}

                for ri, route in enumerate(solution.routes):
                    for node in removed:
                        if node in route:
                            original_routes[node] = ri

                old_edges = set()

                for route in solution.routes:

                    for i in range(len(route) - 1):

                        a = route[i]
                        b = route[i + 1]

                        old_edges.add((a, b))
                        old_edges.add((b, a))
                self._prepare_repair_context(solution, candidate, removed, destroy_name)

                candidate = repair_op(
                    candidate,
                    self.dataset,
                    evaluate_solution,
                    removed,
                    original_routes=original_routes,
                    old_edges=old_edges,
                )
                evaluate_solution(candidate, self.dataset)

                candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)

                if candidate_feasible:
                    accepted = self.accept(candidate.cost, solution.cost, max(temperature, 1e-9))
                else:
                    penalty_ratio = candidate.cost / max(old_cost, 1e-9)
                    accepted = penalty_ratio <= 1.05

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
                        stagnation_counter = 0
                
                if not improved_best:
                    stagnation_counter += 1

                if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                    update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

                n_nodes = max(1, sum(len(r) for r in old_routes))
                route_changes = count_node_route_changes(old_routes, candidate.routes)
                route_change_ratio = route_changes / n_nodes

                reward = self._compute_reward(
                    old_cost=old_cost,
                    candidate_cost=candidate.cost,
                    best_cost=old_best_cost,
                    candidate_feasible=candidate_feasible,
                    accepted=accepted,
                    route_change_ratio=route_change_ratio,
                    global_iter=global_iter,
                )

                if stagnation_counter < 40:
                    next_state = 0
                else:
                    next_state = 1

                if use_rl:
                    update_info = self.selector.update(current_state, action_id, reward, next_state)
                    self.selector.decay_epsilon()
                else:
                    update_info = {"td_error": 0.0}

                recent_actions.append(action_id)
                if len(recent_actions) > 80:
                    recent_actions.pop(0)

                if stagnation_counter > 80:
                    self.selector.boost_tau(cfg.tau_boost_on_stagnation)

                constraint_report = route_constraint_report(candidate.routes, self.dataset)
                tw_violation = sum(
                    vessel["time_window_violation"]
                    for vessel in constraint_report["vessels"]
                )
                # Calculate route temporal spread
                route_spreads = []

                for route in candidate.routes:

                    if len(route) <= 1:
                        continue

                    centers = [
                        (self.dataset.tw_start[n]
                        + self.dataset.tw_end[n]) / 2
                        for n in route
                        ]

                    spread = max(centers) - min(centers)

                    route_spreads.append(spread)

                temporal_spread = (
                    sum(route_spreads) / len(route_spreads)
                    if route_spreads else 0.0
                )

                capacity_over = sum(
                    max(0.0, vessel["load"] - vessel["capacity"])
                    for vessel in constraint_report["vessels"]
                )

                cost_history.append({
                    "episode": episode + 1,
                    "step": step,
                    "iteration": global_iter,
                    "state": current_state,
                    "next_state": next_state,
                    "action_id": action_id,
                    "destroy": destroy_name,
                    "repair": getattr(repair_op, "__name__", "unknown"),
                    "q": q,
                    "tau": self.selector.softmax_tau,
                    "warmup": warmup,
                    "selection_mode": selection_mode,
                    "reward": reward,
                    "td_error": update_info["td_error"],
                    "accepted": accepted,
                    "candidate_feasible": candidate_feasible,
                    "improved_best": improved_best,
                    "old_cost": old_cost,
                    "candidate_cost": candidate.cost,
                    "cost": candidate.cost,
                    "best_cost": best_feasible_cost,
                    "stagnation_steps": stagnation_counter,
                    "temperature": temperature,
                    "tw_violation": tw_violation,
                    "capacity_over": capacity_over,
                    "temporal_spread": temporal_spread,
                    "route_change_ratio": route_change_ratio,
                })

                current_state = next_state
                temperature *= cfg.cooling_rate
                global_iter += 1

                if global_iter % 200 == 0:
                    print(
                        f"{global_iter} | ep={episode + 1} | best={best_feasible_cost:.2f} | "
                        f"state={current_state} | stag={stagnation_counter} | "
                        f"{destroy_name} + {repair_op.__name__}"
                    )

        exec_time = time.time() - t0
        print("best feasible cost:", best_feasible_cost)
        print("Final Q-table:")
        for s in range(self.n_states):
            print(f"  State {s}: {np.round(self.selector.Q[s], 2)}")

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
