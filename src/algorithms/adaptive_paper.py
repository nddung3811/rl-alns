"""Adaptive ALNS variant with RL regime control."""

from __future__ import annotations

import math
import random
import time
from copy import deepcopy
from typing import Any

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from src.operators.destroy import (
    neighbor_graph_removal,
    random_removal,
    shaw_removal,
    temporal_outlier_removal,
    worst_removal,
    update_neighbor_graph,
)
from .evaluation import evaluate_solution
from src.operators.repair import greedy_insert, regret_insert, smart_regret_insert
from .rl.online_q import OnlineQLearningSelector, OnlineQConfig


class ALNS_ada_paper(BaseALNS):
    """ALNS variant with adaptive operator weights and RL regime control."""

    def __init__(self, dataset: Any, selector: OnlineQLearningSelector | None = None, q_config: OnlineQConfig | None = None, **kwargs: Any):
        super().__init__(dataset=dataset, elite_size=config.ALNS_BASE_CONFIG["elite_size"])
        self.destroy_ops = ["neighbor_graph", "shaw", "random", "worst", "temporal_outlier"]
        self.repair_ops = [
            regret_insert,
            greedy_insert,
            smart_regret_insert,
        ]
        self.destroy_weights = {op: 1.0 for op in self.destroy_ops}
        self.repair_weights = {op: 1.0 for op in self.repair_ops}
        self.rho = config.ALNS_ADA_CONFIG["rho"]
        
        self.q_config = q_config or OnlineQConfig()
        if selector is None or not isinstance(selector, OnlineQLearningSelector):
            self.selector = OnlineQLearningSelector(
                n_states=12,
                n_actions=4,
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

    @staticmethod
    def weighted_choice(items, weights):
        total = sum(weights)
        if total <= 0:
            return random.choice(items)
        threshold = random.uniform(0, total)
        cumulative = 0.0
        for item, weight in zip(items, weights):
            cumulative += weight
            if threshold <= cumulative:
                return item
        return items[-1]

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def apply_destroy(self, op_name, solution, q, best_cost=float("inf")):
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
            return temporal_outlier_removal(solution, self.dataset, q)
        raise ValueError(f"Unknown destroy operator: {op_name}")

    def solve(self, iterations=None, **kwargs):
        if iterations is None:
            iterations = config.ALNS_ADA_CONFIG["iterations"]
        log_every = max(1, int(getattr(config, "RL_PROGRESS_LOG_EVERY", 500)))

        warmup_steps = int(iterations * self.q_config.warmup_fraction)

        t0 = time.time()
        solution = self.initial_solution()
        evaluate_solution(solution, self.dataset)
        initial_solution = solution.copy()
        initial_cost = solution.cost
        
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        elite_pool = []
        cost_history = []
        best_iter = 0
        temperature = config.ALNS_ADA_CONFIG["initial_temperature"]

        if solution_is_feasible(solution.routes, self.dataset):
            best_feasible_solution = deepcopy(solution)
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        # Window logic
        window_size = 50
        window_best_cost = best_feasible_cost
        window_feasible_count = 0
        window_start_state = 0
        current_regime = 1  # 1 = BALANCED by default
        selection_mode = "init"
        reward = 0.0

        for iteration in range(iterations):
            old_cost = solution.cost
            prev_best_feasible_cost = best_feasible_cost
            old_stagnation_steps = iteration - best_iter
            current_feasible = solution_is_feasible(solution.routes, self.dataset)
            no_improve = old_stagnation_steps
            
            # ------------------------------------------------------------------
            # RL REGIME CONTROL (per window)
            # ------------------------------------------------------------------
            if iteration % window_size == 0:
                if iteration > 0:
                    # Calculate reward for the past window
                    if math.isfinite(window_best_cost) and window_best_cost > 0:
                        reward = (window_best_cost - best_feasible_cost) / window_best_cost * 100.0
                    else:
                        reward = 0.0
                        
                    if reward == 0.0:
                        reward = -0.1  # small penalty for no improvement

                # Determine Next State
                stagnation_bin = 0 if no_improve < 50 else (1 if no_improve < 150 else 2)
                recent_improvement = 1 if (window_best_cost - best_feasible_cost) > 0 else 0
                feasible_ratio = window_feasible_count / max(1, window_size)
                feasible_ratio_bin = 1 if feasible_ratio >= 0.5 else 0
                
                next_state = stagnation_bin * 4 + recent_improvement * 2 + feasible_ratio_bin
                
                # Update Q-table
                if iteration > 0 and iteration >= warmup_steps:
                    self.selector.update(window_start_state, current_regime, reward, next_state)
                
                # Select Next Regime
                if iteration < warmup_steps:
                    selection = self.selector.random_action()
                    current_regime = selection["action_id"]
                    selection_mode = selection["mode"]
                else:
                    selection = self.selector.select_action(next_state)
                    current_regime = selection["action_id"]
                    selection_mode = selection["mode"]
                
                # Reset Window
                window_best_cost = best_feasible_cost
                window_feasible_count = 0
                window_start_state = next_state

            # ------------------------------------------------------------------
            # APPLY REGIME
            # ------------------------------------------------------------------
            if current_regime == 0:  # EXPLOIT
                q_multi = 0.8
                acc_soft = 0.98
                destroy_biases = {"neighbor_graph": 1.3, "worst": 1.2, "random": 0.8, "shaw": 1.0, "temporal_outlier": 1.1}
            elif current_regime == 1:  # BALANCED
                q_multi = 1.0
                acc_soft = 1.0
                destroy_biases = {op: 1.0 for op in self.destroy_ops}
            elif current_regime == 2:  # DIVERSIFY
                q_multi = 1.2
                acc_soft = 1.05
                destroy_biases = {"shaw": 1.3, "random": 1.2, "neighbor_graph": 1.0, "worst": 1.0, "temporal_outlier": 1.4}
            else:  # CHAOS (current_regime == 3)
                q_multi = random.uniform(1.3, 1.8)
                acc_soft = 1.10
                destroy_biases = {"random": 1.7, "neighbor_graph": 0.7, "shaw": 1.0, "worst": 1.0, "temporal_outlier": 1.5}

            # ------------------------------------------------------------------
            # OPERATOR SELECTION (Adaptive Roulette + Minimum Survival)
            # ------------------------------------------------------------------
            avg_destroy_weight = sum(self.destroy_weights.values()) / len(self.destroy_ops)
            eff_destroy_weights = []
            for op in self.destroy_ops:
                base_w = max(self.destroy_weights[op], 0.05 * avg_destroy_weight)
                eff_destroy_weights.append(base_w * destroy_biases.get(op, 1.0))
                
            avg_repair_weight = sum(self.repair_weights.values()) / len(self.repair_ops)
            eff_repair_weights = []
            for op in self.repair_ops:
                base_w = max(self.repair_weights[op], 0.05 * avg_repair_weight)
                eff_repair_weights.append(base_w)
                
            destroy_name = self.weighted_choice(self.destroy_ops, eff_destroy_weights)
            repair_op = self.weighted_choice(self.repair_ops, eff_repair_weights)

            # ------------------------------------------------------------------
            # STOCHASTIC DESTROY SIZE
            # ------------------------------------------------------------------
            candidate = solution.copy()
            if destroy_name == "neighbor_graph":
                base_q = random.randint(2, 8)
            elif destroy_name == "shaw":
                base_q = random.randint(4, 12)
            elif destroy_name == "random":
                base_q = random.randint(2, 12)
            elif destroy_name == "worst":
                base_q = random.randint(3, 10)
            elif destroy_name == "temporal_outlier":
                base_q = random.randint(3, 9)
            else:
                base_q = 1

            q = max(1, int(base_q * q_multi))

            removed = self.apply_destroy(destroy_name, candidate, q, best_feasible_cost)
            self._prepare_repair_context(solution, candidate, removed, destroy_name)
            candidate = repair_op(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_cost = candidate.cost
            candidate_is_feasible = solution_is_feasible(candidate.routes, self.dataset)
            improved_best_feasible = False

            if candidate_is_feasible:
                window_feasible_count += 1
                if candidate_cost < prev_best_feasible_cost:
                    best_feasible_solution = deepcopy(candidate)
                    best_feasible_cost = candidate_cost
                    best_iter = iteration
                    improved_best_feasible = True
                self._store_elite(elite_pool, candidate)

            # ------------------------------------------------------------------
            # ACCEPTANCE
            # ------------------------------------------------------------------
            accepted = False
            if candidate_is_feasible and not current_feasible:
                accepted = candidate_cost <= old_cost * 1.2
            elif current_feasible and not candidate_is_feasible:
                penalty_ratio = candidate_cost / max(old_cost, 1e-9)
                accepted = penalty_ratio <= (1.05 * acc_soft)
            else:
                accepted = self.accept(candidate_cost, old_cost, temperature * acc_soft)

            if accepted:
                solution = candidate

            if accepted and candidate_is_feasible and candidate_cost <= 1.05 * best_feasible_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate_cost)

            # ------------------------------------------------------------------
            # ADAPTIVE WEIGHT UPDATE
            # ------------------------------------------------------------------
            reward_ada = 0.5
            if improved_best_feasible:
                reward_ada = 8
            elif candidate_is_feasible and candidate_cost < old_cost:
                reward_ada = 5
            elif candidate_cost < old_cost:
                reward_ada = 3
            elif accepted:
                reward_ada = 1

            self.destroy_weights[destroy_name] = (1 - self.rho) * self.destroy_weights[destroy_name] + self.rho * reward_ada
            self.repair_weights[repair_op] = (1 - self.rho) * self.repair_weights[repair_op] + self.rho * reward_ada

            temperature *= config.ALNS_ADA_CONFIG["cooling_rate"]

            if iteration - best_iter >= config.ALNS_ADA_CONFIG["restart_stagnation"] and elite_pool:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    temperature = max(temperature, config.ALNS_ADA_CONFIG["restart_temperature_floor"])
                    best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            if iteration >= warmup_steps:
                self.selector.decay()

            # ------------------------------------------------------------------
            # LOGGING
            # ------------------------------------------------------------------
            constraint_report = route_constraint_report(candidate.routes, self.dataset)
            tw_violation = sum(
                vessel["time_window_violation"]
                for vessel in constraint_report["vessels"]
            )
            capacity_over = sum(
                max(0.0, vessel["load"] - vessel["capacity"])
                for vessel in constraint_report["vessels"]
            )

            cost_history.append({
                "iteration": iteration,
                "time_elapsed": time.time() - t0,
                "cost": candidate_cost,
                "best_cost": best_feasible_cost,
                "old_cost": old_cost,
                "candidate_cost": candidate_cost,
                "best_before": prev_best_feasible_cost,
                "best_after": best_feasible_cost,
                "destroy": destroy_name,
                "repair": repair_op.__name__,
                "strength": q_multi,
                "q": q,
                "accepted": accepted,
                "candidate_feasible": candidate_is_feasible,
                "improved_best": improved_best_feasible,
                "reward": reward_ada,
                "window_reward": reward if iteration % window_size == 0 else 0.0,
                "regime_action": current_regime,
                "state": window_start_state,
                "selection_mode": selection_mode,
                "epsilon": self.selector.softmax_tau,
                "destroy_weight": self.destroy_weights[destroy_name],
                "repair_weight": self.repair_weights[repair_op],
                "tw_violation": tw_violation,
                "capacity_over": capacity_over,
                "temperature": temperature,
            })

            if ((iteration + 1) % log_every == 0) or (iteration == iterations - 1):
                current_feasible = solution_is_feasible(solution.routes, self.dataset)
                used_vessels = sum(1 for route in solution.routes if route)
                best_txt = f"{best_feasible_cost:.2f}" if best_feasible_solution is not None else "inf"
                print(
                    f"    [ALNS-Ada-Paper] iter {iteration + 1}/{iterations} | "
                    f"curr={solution.cost:.2f} | best={best_txt} | "
                    f"feasible={current_feasible} | used={used_vessels}"
                )

        exec_time = time.time() - t0
        print("best feasible cost:", best_feasible_cost)

        if best_feasible_solution is None:
            print("WARNING: no feasible solution found")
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


__all__ = ["ALNS_ada_paper"]
