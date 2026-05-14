from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

import config
from src.utils.fitness import solution_is_feasible
from src.utils.initialization import construct_initial_solution

from ..base_alns import BaseALNS
from src.operators.destroy import update_neighbor_graph
from ..evaluation import evaluate_solution
from .operator_utils import choose_destroy_q, compute_state, curated_actions, edge_diversity, route_edges


@dataclass(frozen=True)
class OnlineQConfig:
    episodes: int = 1
    steps_per_episode: int = 400
    warmup_fraction: float = 0.10
    alpha: float = 0.10
    gamma: float = 0.20
    softmax_tau: float = 1.2
    softmax_tau_min: float = 0.5
    softmax_tau_decay: float = 0.9995
    q_init: float = 0.0
    q_noise: float = 1e-3
    initial_temperature: float = 1000.0
    cooling_rate: float = 0.9990
    restart_temperature_floor: float = 100.0
    elite_size: int = 5


class OnlineQLearningSelector:
    def __init__(self, n_states=9, n_actions=10, alpha=0.10, gamma=0.20, softmax_tau=1.2, softmax_tau_min=0.5, softmax_tau_decay=0.9995, q_init=0.0, q_noise=1e-3, **kwargs):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.softmax_tau = softmax_tau
        self.softmax_tau_min = softmax_tau_min
        self.softmax_tau_decay = softmax_tau_decay
        self.q_init = q_init
        self.q_noise = q_noise
        self.reset()

    def reset(self):
        noise = np.random.uniform(-self.q_noise, self.q_noise, size=(self.n_states, self.n_actions))
        self.Q = np.full((self.n_states, self.n_actions), self.q_init, dtype=float) + noise

    def random_action(self):
        return {"action_id": random.randrange(self.n_actions), "mode": "warmup_random"}

    def select_action(self, state):
        q = self.Q[state]
        exp_q = np.exp((q - np.max(q)) / max(1e-6, self.softmax_tau))
        p = exp_q / np.sum(exp_q)
        a = int(np.random.choice(self.n_actions, p=p))
        return {"action_id": a, "mode": "softmax", "q_value": float(self.Q[state, a])}

    def update(self, state, action_id, reward, next_state):
        best_next = float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action_id]
        self.Q[state, action_id] += self.alpha * td_error
        return td_error

    def decay(self):
        self.softmax_tau = max(self.softmax_tau_min, self.softmax_tau * self.softmax_tau_decay)


class ALNS_RL_OnlinePaperQ(BaseALNS):
    n_states = 9
    online_evaluation = True
    destroy_strength = [1.0]
    selector_class = OnlineQLearningSelector

    def __init__(self, dataset: Any, selector: OnlineQLearningSelector | None = None, q_config: OnlineQConfig | None = None, episode: int = 1, **kwargs: Any) -> None:
        self.q_config = q_config or OnlineQConfig()
        super().__init__(dataset=dataset, elite_size=self.q_config.elite_size)
        self.actions = curated_actions()
        self.n_actions = len(self.actions)
        # Compatibility with training service bootstrap.
        self.destroy_ops = [a[1] for a in self.actions]
        self.repair_ops = [a[2] for a in self.actions]
        self.selector = selector or OnlineQLearningSelector(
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

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _choose_destroy_q(self):
        return choose_destroy_q(len(self.dataset.debris_indices))

    def _apply_destroy(self, destroy_op, candidate, q, best_feasible_cost):
        name = destroy_op.__name__
        if name == "route_removal":
            return destroy_op(candidate)
        if name == "neighbor_graph_removal":
            return destroy_op(candidate, self.dataset, self.neighbor_graph, q, best_feasible_cost)
        if name == "shaw_removal":
            return destroy_op(candidate, self.dataset, q, self.relatedness_matrix)
        if name in {"worst_removal", "fuel_marginal_removal"}:
            return destroy_op(candidate, self.dataset, evaluate_solution, q)
        if name == "random_removal":
            return destroy_op(candidate, q)
        return destroy_op(candidate, self.dataset, q)

    def _reward(self, old_cost, candidate_cost, accepted, candidate_feasible, improved_best, old_routes, env_routes, removed_count):
        delta = (old_cost - candidate_cost) / max(abs(old_cost), 1e-9)
        reward = float(np.clip(25.0 * delta, -2.0, 2.0))
        if candidate_feasible and improved_best:
            reward += 8.0
        if accepted and candidate_feasible:
            reward += 0.2
        elif accepted and not candidate_feasible:
            reward -= 0.4
        else:
            reward -= 0.35
        if accepted and edge_diversity(old_routes, env_routes) < 0.05 and removed_count >= 4:
            reward -= 0.3
        return float(np.clip(reward, -3.0, 8.0))

    def solve(self, iterations: int | None = None, episodes: int | None = None, steps_per_episode: int | None = None, **_: Any):
        cfg = self.q_config
        if iterations is not None:
            episodes = 1
            steps_per_episode = int(iterations)
        episodes = int(episodes if episodes is not None else cfg.episodes)
        steps_per_episode = int(steps_per_episode if steps_per_episode is not None else cfg.steps_per_episode)

        self.selector.reset()
        t0 = time.time()
        solution = self.initial_solution()
        evaluate_solution(solution, self.dataset)
        initial_solution = solution.copy()
        initial_cost = solution.cost

        best_feasible_solution = solution.copy() if solution_is_feasible(solution.routes, self.dataset) else None
        best_feasible_cost = solution.cost if best_feasible_solution is not None else float("inf")
        current_feasible = best_feasible_solution is not None
        elite_pool = []
        if current_feasible:
            self._store_elite(elite_pool, solution)
        best_iter = 0
        state = compute_state(0, solution.routes, solution.routes)
        temperature = cfg.initial_temperature
        history = []
        action_freq = {i: 0 for i in range(self.n_actions)}

        for ep in range(episodes):
            for step in range(steps_per_episode):
                iteration = ep * steps_per_episode + step
                old_cost = solution.cost
                old_routes = [r[:] for r in solution.routes]
                old_edges = route_edges(old_routes)
                original_routes = {node: ri for ri, route in enumerate(old_routes) for node in route}
                stagnation = iteration - best_iter

                if iteration < int(cfg.warmup_fraction * max(1, episodes * steps_per_episode)):
                    sel = self.selector.random_action()
                else:
                    sel = self.selector.select_action(state)
                action_id = sel["action_id"]
                action_freq[action_id] += 1
                action_name, destroy_op, repair_op = self.actions[action_id]

                q = self._choose_destroy_q()
                if destroy_op.__name__ == "boundary_removal":
                    q = max(4, min(7, q))
                if destroy_op.__name__ == "load_balanced_removal":
                    q = max(3, min(6, q))

                candidate = solution.copy()
                removed = self._apply_destroy(destroy_op, candidate, q, best_feasible_cost)
                self._prepare_repair_context(solution, candidate, removed, destroy_op.__name__)
                candidate = repair_op(candidate, self.dataset, evaluate_solution, removed, original_routes=original_routes, old_edges=old_edges, old_cost=old_cost)
                evaluate_solution(candidate, self.dataset)
                candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)

                improved_best = False
                if candidate_feasible and candidate.cost < best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    improved_best = True

                if candidate_feasible and not current_feasible:
                    accepted = True
                elif current_feasible and not candidate_feasible:
                    accepted = False
                else:
                    accepted = self.accept(candidate.cost, old_cost, max(temperature, 1e-9))

                candidate_routes = [r[:] for r in candidate.routes]
                if accepted:
                    solution = candidate
                    current_feasible = candidate_feasible
                    env_routes = candidate_routes
                else:
                    env_routes = old_routes

                if candidate_feasible:
                    self._store_elite(elite_pool, candidate)
                if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                    update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

                next_state = compute_state(stagnation, old_routes, env_routes)
                reward = self._reward(old_cost, candidate.cost, accepted, candidate_feasible, improved_best, old_routes, env_routes, len(removed))
                td_error = self.selector.update(state, action_id, reward, next_state)
                self.selector.decay()

                history.append({
                    "iteration": iteration,
                    "state": state,
                    "action_id": action_id,
                    "action_name": action_name,
                    "reward": reward,
                    "accepted": accepted,
                    "candidate_feasible": candidate_feasible,
                    "current_feasible": current_feasible,
                    "old_cost": old_cost,
                    "candidate_cost": candidate.cost,
                    "best_cost": best_feasible_cost,
                    "edge_diversity": edge_diversity(old_routes, env_routes),
                    "q": q,
                    "removed_count": len(removed),
                    "td_error": td_error,
                })

                state = next_state
                temperature *= cfg.cooling_rate

                if iteration - best_iter >= config.ALNS_Q_CONFIG.get("restart_stagnation", 2000) and elite_pool:
                    restarted = self._restart_from_elite(elite_pool)
                    if restarted is not None:
                        solution = restarted
                        current_feasible = solution_is_feasible(solution.routes, self.dataset)
                        state = compute_state(0, solution.routes, solution.routes)
                    self.selector.softmax_tau = max(self.selector.softmax_tau, 0.8)
                    temperature = max(temperature, cfg.restart_temperature_floor)
                    best_iter = iteration

        exec_time = time.time() - t0
        if best_feasible_solution is None:
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "cost_history": history,
                "action_frequency": action_freq,
            }
        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "cost_history": history,
            "action_frequency": action_freq,
        }


ALNS_Q_OnlinePaper = ALNS_RL_OnlinePaperQ

__all__ = ["ALNS_RL_OnlinePaperQ", "ALNS_Q_OnlinePaper", "OnlineQLearningSelector", "OnlineQConfig"]
