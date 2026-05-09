"""Contextual RL-ALNS framework for search-phase-aware operator selection."""

from __future__ import annotations

import math
import os
import random
import time
from collections import deque
from copy import deepcopy

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from .destroy import (
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    temporal_outlier_removal,
    update_neighbor_graph,
    worst_removal,
)
from .evaluation import evaluate_solution
from .repair import (
    greedy_insert,
    regret_insert,
    structural_regret3_insert,
    temporal_corridor_regret,
)


def count_node_route_changes(old_routes: list[list[int]], new_routes: list[list[int]]) -> int:
    """Count how many nodes changed routes."""
    old_mapping = {}
    for ri, route in enumerate(old_routes):
        for node in route:
            old_mapping[node] = ri
    
    new_mapping = {}
    for ri, route in enumerate(new_routes):
        for node in route:
            new_mapping[node] = ri
    
    changed = 0
    for node in old_mapping:
        if node in new_mapping and old_mapping[node] != new_mapping[node]:
            changed += 1
    
    return changed


class QLearningOperatorSelector:
    """Tabular Softmax selector for the 9-state, 20-action contextual RL-ALNS."""

    def __init__(
        self,
        n_states=9,
        n_actions=20,
        alpha=config.Q_LEARNING_CONFIG.get("alpha", 0.1),
        gamma=config.Q_LEARNING_CONFIG.get("gamma", 0.2),
        tau_start=1.5,
        tau_end=0.5,
        tau_decay=None,
        q_init=0.0,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.tau_start = tau_start
        self.tau = tau_start
        self.tau_min = tau_end
        self.tau_decay = tau_decay or 0.9995
        self.q_init = q_init
        
        self.Q = np.ones((n_states, n_actions)) * q_init
        self.visits = np.zeros((n_states, n_actions), dtype=int)
        self.sum_rewards = np.zeros((n_states, n_actions), dtype=float)

    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(
            path,
            Q=self.Q,
            visits=self.visits,
            sum_rewards=self.sum_rewards,
            tau=np.array([self.tau], dtype=float),
        )

    def load(self, path):
        if not os.path.exists(path):
            self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init
            self.visits = np.zeros((self.n_states, self.n_actions), dtype=int)
            self.sum_rewards = np.zeros((self.n_states, self.n_actions), dtype=float)
            return False

        data = np.load(path)
        if "Q" in data and data["Q"].shape == self.Q.shape:
            self.Q = data["Q"].copy()
            if "visits" in data and data["visits"].shape == self.visits.shape:
                self.visits = data["visits"].copy()
            if "sum_rewards" in data and data["sum_rewards"].shape == self.sum_rewards.shape:
                self.sum_rewards = data["sum_rewards"].copy()
            if "tau" in data:
                self.tau = max(self.tau_min, float(np.asarray(data["tau"]).reshape(-1)[0]))
            return True
        return False

    def select_action(self, state, explore_p=0.0):
        if random.random() < explore_p:
            action_id = random.randrange(self.n_actions)
            return {
                "action_id": action_id,
                "mode": "forced_explore",
                "q_value": float(self.Q[state, action_id]),
                "tau": self.tau,
            }

        q_vals = self.Q[state]
        max_q = np.max(q_vals)
        
        # Softmax Policy
        exp_q = np.exp((q_vals - max_q) / self.tau)
        probs = exp_q / np.sum(exp_q)
        
        action_id = int(np.random.choice(self.n_actions, p=probs))
        return {
            "action_id": action_id,
            "mode": "softmax",
            "q_value": float(self.Q[state, action_id]),
            "tau": self.tau,
        }

    def update(self, state, action_id, reward, next_state):
        self.visits[state, action_id] += 1
        self.sum_rewards[state, action_id] += reward
        
        best_next = float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action_id]
        
        old_q = float(self.Q[state, action_id])
        self.Q[state, action_id] += self.alpha * td_error
        
        return {
            "td_target": float(td_target),
            "best_next": float(best_next),
            "td_error": float(td_error),
            "old_q": old_q,
            "new_q": float(self.Q[state, action_id]),
        }

    def decay_tau(self):
        self.tau = max(self.tau_min, self.tau * self.tau_decay)

    def set_tau(self, value):
        self.tau = max(self.tau_min, float(value))


class QLearningDiagnostics:
    """Minimal diagnostics stub — kept for backward compatibility."""

    def __init__(self, dataset_name, episode=1):
        self.dataset_name = dataset_name
        self.episode = episode

    def maybe_record_q_snapshot(self, iteration, selector):
        pass

    def flush(self, selector):
        return {}


class RLBaseALNS(BaseALNS):
    """Contextual RL search loop with Softmax policy and 9 compact states."""

    selector_class = QLearningOperatorSelector

    def __init__(self, dataset, selector=None, diagnostics=None, episode=1):
        super().__init__(dataset=dataset, elite_size=config.ALNS_Q_CONFIG.get("elite_size", 5))
        self.episode = episode
        self.n_states = 9
        
        self.destroy_ops = [
            random_removal,
            shaw_removal,
            worst_removal,
            neighbor_graph_removal,
            temporal_outlier_removal,
        ]
        
        self.repair_ops = [
            greedy_insert,
            regret_insert,
            structural_regret3_insert,
            temporal_corridor_regret,
        ]
        
        # Build 20 actions
        self.actions = []
        for d_op in self.destroy_ops:
            for r_op in self.repair_ops:
                self.actions.append((d_op, r_op))
                
        self.n_actions = len(self.actions)

        self.selector = selector or self.selector_class(
            n_states=self.n_states,
            n_actions=self.n_actions,
        )
        self.diagnostics = diagnostics

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    # ------------------------------------------------------------------
    # State Computation
    # ------------------------------------------------------------------

    def _compute_stagnation_bin(self, stagnation_steps):
        if stagnation_steps <= 50:
            return 0  # improving
        if stagnation_steps <= 200:
            return 1  # stagnating
        return 2      # deep stagnation

    def _compute_diversity_bin(self, old_routes, new_routes):
        changes = count_node_route_changes(old_routes, new_routes)
        total_nodes = max(1, sum(len(r) for r in old_routes))
        ratio = changes / total_nodes
        
        if ratio < 0.03:
            return 0  # rigid
        if ratio < 0.12:
            return 1  # moderate
        return 2      # diverse

    def _compute_state(self, stagnation_steps, old_routes, new_routes):
        stag = self._compute_stagnation_bin(stagnation_steps)
        div = self._compute_diversity_bin(old_routes, new_routes)
        return stag * 3 + div

    # ------------------------------------------------------------------
    # Action Logic
    # ------------------------------------------------------------------

    def _get_dynamic_q(self, destroy_op, n_nodes):
        if destroy_op == random_removal:
            q = random.randint(2, 5)
        elif destroy_op == temporal_outlier_removal:
            q = random.randint(7, 12)
        else: # shaw, worst, neighbor_graph
            q = random.randint(4, 9)
            
        return min(q, max(0, n_nodes - 1))

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        candidate_cost, 
        old_cost, 
        accepted,
        improved_best, 
        diversity_ratio, 
        old_state, 
        new_state
    ):
        # 1. Base Reward
        if improved_best:
            reward = 5.0
        elif candidate_cost < old_cost:
            reward = 1.0
        elif accepted:
            reward = 0.2
        else:
            reward = -1.0
            
        # 2. Diversification Bonus
        if accepted:
            reward += 0.35 * diversity_ratio
            
        # 3. Breakout Bonus
        if improved_best:
            reward += 0.8 * diversity_ratio
            
        # 4. Transition Reward
        # old_state and new_state decoded:
        # stag = state // 3, div = state % 3
        old_stag, old_div = old_state // 3, old_state % 3
        new_stag, new_div = new_state // 3, new_state % 3
        
        # rigid -> moderate
        if old_div == 0 and new_div == 1:
            reward += 0.2
        # rigid -> diverse
        elif old_div == 0 and new_div == 2:
            reward += 0.4
            
        # deep stagnation -> stagnating
        if old_stag == 2 and new_stag == 1:
            reward += 0.5
        # deep stagnation -> improving
        elif old_stag == 2 and new_stag == 0:
            reward += 0.8
            
        # BAD transitions
        # deep rigid -> deep rigid (2*3+0=6 -> 6)
        if old_state == 6 and new_state == 6:
            reward -= 1.2
        # deep diverse -> deep diverse (2*3+2=8 -> 8)
        elif old_state == 8 and new_state == 8:
            reward -= 0.15
            
        return float(reward)

    # ------------------------------------------------------------------
    # Main solve loop
    # ------------------------------------------------------------------

    def solve(self, iterations=None, diagnostics_label=None, learn=True):
        if iterations is None:
            iterations = config.ALNS_Q_CONFIG.get("iterations", 25000)
            
        if learn and self.selector.tau_start > self.selector.tau_min:
            decay = (self.selector.tau_min / self.selector.tau_start) ** (1.0 / max(1, iterations))
            self.selector.tau_decay = decay
            self.selector.tau = self.selector.tau_start

        t0 = time.time()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        best_iter = 0
        elite_pool = []
        cost_history = []
        
        recent_actions = deque(maxlen=50)

        current_feasible = solution_is_feasible(solution.routes, self.dataset)
        if current_feasible:
            best_feasible_solution = solution.copy()
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        temperature = config.ALNS_Q_CONFIG.get("initial_temperature", 1000.0)
        
        state = self._compute_state(0, solution.routes, solution.routes)

        if self.diagnostics is None:
            dataset_name = getattr(self.dataset, "csv_filename", "dataset")
            self.diagnostics = QLearningDiagnostics(diagnostics_label or dataset_name, episode=self.episode)

        for iteration in range(iterations):
            old_cost = solution.cost
            old_routes = [r[:] for r in solution.routes]
            prev_best_feasible_cost = best_feasible_cost
            stagnation = iteration - best_iter
            
            # Policy Collapse Protection
            explore_p = 0.0
            if len(recent_actions) == recent_actions.maxlen:
                counts = {}
                for a in recent_actions:
                    counts[a] = counts.get(a, 0) + 1
                max_ratio = max(counts.values()) / len(recent_actions)
                if max_ratio > 0.60:
                    explore_p = 0.05 + 0.20 * max_ratio

            # Loop until a valid action is found (to handle early greedy suppression)
            while True:
                selection = self.selector.select_action(state, explore_p=explore_p)
                action_id = selection["action_id"]
                destroy_op, repair_op = self.actions[action_id]
                
                # Early greedy suppression
                if iteration < 1000 and repair_op == greedy_insert:
                    # 50% chance to reject greedy early on
                    if random.random() < 0.5:
                        continue
                break
                
            recent_actions.append(action_id)

            candidate = solution.copy()
            n_nodes = len(candidate.all_nodes())
            
            q_val = self._get_dynamic_q(destroy_op, n_nodes)

            removed = []
            if q_val > 0:
                if destroy_op == random_removal:
                    removed = random_removal(candidate, q_val)
                elif destroy_op == shaw_removal:
                    removed = shaw_removal(candidate, self.dataset, q_val, self.relatedness_matrix)
                elif destroy_op == worst_removal:
                    removed = worst_removal(candidate, self.dataset, evaluate_solution, q_val)
                elif destroy_op == neighbor_graph_removal:
                    removed = neighbor_graph_removal(candidate, self.dataset, self.neighbor_graph, q_val, best_feasible_cost)
                elif destroy_op == temporal_outlier_removal:
                    removed = temporal_outlier_removal(candidate, self.dataset, q_val)

            self._prepare_repair_context(solution, candidate, removed, destroy_op.__name__)
            
            candidate = repair_op(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best = False

            if candidate_feasible:
                if candidate.cost < prev_best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    improved_best = True
                self._store_elite(elite_pool, candidate)

            # Acceptance
            if candidate_feasible and not current_feasible:
                accepted = True
            elif current_feasible and not candidate_feasible:
                accepted = False
            else:
                accepted = self.accept(candidate.cost, old_cost, temperature)
            
            candidate_routes = [r[:] for r in candidate.routes]
            
            # Compute diversity ratio
            changes = count_node_route_changes(old_routes, candidate_routes)
            total_nodes = max(1, sum(len(r) for r in old_routes))
            diversity_ratio = changes / total_nodes

            if accepted:
                solution = candidate
                current_feasible = candidate_feasible

            if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

            next_state = self._compute_state(
                stagnation, old_routes, candidate_routes
            )

            reward = self._compute_reward(
                candidate.cost, old_cost, accepted,
                improved_best, diversity_ratio, state, next_state
            )

            if learn:
                self.selector.update(state, action_id, reward, next_state)
                self.selector.decay_tau()
                
            # Log full offline transition
            cost_history.append({
                "iteration": iteration,
                "time_elapsed": time.time() - t0,
                "old_state": state,
                "action_id": action_id,
                "reward": reward,
                "new_state": next_state,
                "candidate_cost": candidate.cost if candidate_feasible else float("inf"),
                "improved_best": improved_best,
                "accepted": accepted,
                "diversity_ratio": diversity_ratio,
                "stagnation_steps": stagnation,
                "destroy": destroy_op.__name__,
                "repair": repair_op.__name__,
                "q": q_val,
                "state_action_visits": self.selector.visits[state, action_id],
                "state_action_avg_reward": (self.selector.sum_rewards[state, action_id] / self.selector.visits[state, action_id]) if self.selector.visits[state, action_id] > 0 else 0.0,
            })

            state = next_state
            temperature *= config.ALNS_Q_CONFIG.get("cooling_rate", 0.999)

            # Restart from elite on deep stagnation
            if iteration - best_iter >= config.ALNS_Q_CONFIG.get("restart_stagnation", 2000):
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    current_feasible = solution_is_feasible(solution.routes, self.dataset)
                    state = self._compute_state(0, solution.routes, solution.routes)
                
                self.selector.set_tau(max(self.selector.tau, 1.0))
                temperature = max(temperature, config.ALNS_Q_CONFIG.get("restart_temperature_floor", 100.0))
                best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            if iteration % 200 == 0:
                print(f"{iteration} | best={best_feasible_cost:.2f} | {destroy_op.__name__}+{repair_op.__name__} | state={state} | tau={self.selector.tau:.2f}")

        exec_time = time.time() - t0
        diagnostics_files = self.diagnostics.flush(self.selector)
        print("best feasible cost:", best_feasible_cost)

        if best_feasible_solution is None:
            return {
                "initial_solution": initial_solution,
                "initial_cost": initial_cost,
                "final_solution": None,
                "final_cost": float("inf"),
                "final_routes": [],
                "execution_time": exec_time,
                "diagnostics_files": diagnostics_files,
                "cost_history": cost_history,
            }
            
        return {
            "initial_solution": initial_solution,
            "initial_cost": initial_cost,
            "final_solution": best_feasible_solution,
            "final_cost": best_feasible_cost,
            "final_routes": best_feasible_solution.routes,
            "execution_time": exec_time,
            "diagnostics_files": diagnostics_files,
            "cost_history": cost_history,
        }

__all__ = ["QLearningOperatorSelector", "QLearningDiagnostics", "RLBaseALNS"]
