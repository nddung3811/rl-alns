"""Shared RL components for ALNS operator selection."""

from __future__ import annotations

import csv
import math
import os
import random
import time

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from .base_alns import BaseALNS
from .destroy import (
    bad_edge_removal,
    distance_removal,
    load_balanced_removal,
    neighbor_graph_removal,
    random_removal,
    route_removal,
    shaw_removal,
    update_neighbor_graph,
    worst_removal,
)
from .evaluation import evaluate_solution
from .repair import greedy_insert, regret_insert, smart_regret_insert


class QLearningOperatorSelector:
    """Tabular selector shared by Q-learning and SARSA variants."""

    def __init__(
        self,
        n_destroy=4,
        n_repair=4,
        n_strength=3,
        n_states=72,
        alpha=config.Q_LEARNING_CONFIG.get("alpha", 0.15),
        gamma=config.Q_LEARNING_CONFIG.get("gamma", 0.2),
        softmax_tau=config.Q_LEARNING_CONFIG.get("softmax_tau", config.Q_LEARNING_CONFIG.get("epsilon", 0.2)),
        tau_decay=config.Q_LEARNING_CONFIG.get("tau_decay", config.Q_LEARNING_CONFIG.get("epsilon_decay", 0.9995)),
        min_tau=config.Q_LEARNING_CONFIG.get("min_tau", config.Q_LEARNING_CONFIG.get("min_epsilon", 0.1)),
        update_rule="q_learning",
    ):
        self.n_destroy = n_destroy
        self.n_repair = n_repair
        self.n_strength = n_strength
        self.n_actions = n_destroy * n_repair * n_strength
        self.n_states = n_states
        self.alpha = alpha
        self.gamma = gamma
        self.softmax_tau = softmax_tau
        self.tau_decay = tau_decay
        self.min_tau = min_tau
        self.update_rule = update_rule
        self.softmax_tau_min = config.Q_LEARNING_CONFIG.get("softmax_tau_min", 0.2)
        self.softmax_tau_max = config.Q_LEARNING_CONFIG.get("softmax_tau_max", 1.25)
        self.q_init = config.Q_LEARNING_CONFIG.get("q_init", 1.0)
        self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init

    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(
            path,
            Q=self.Q,
            softmax_tau=np.array([self.softmax_tau], dtype=float),
            epsilon=np.array([self.softmax_tau], dtype=float),
        )

    def load(self, path):
        if not os.path.exists(path):
            self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init
            return False

        data = np.load(path)
        if "Q" not in data:
            self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init
            return False

        q_data = data["Q"]
        if q_data.shape != (self.n_states, self.n_actions):
            self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init
            return False

        self.Q = q_data.copy()
        if "softmax_tau" in data:
            self.softmax_tau = max(self.min_tau, float(np.asarray(data["softmax_tau"]).reshape(-1)[0]))
        elif "epsilon" in data:
            self.softmax_tau = max(self.min_tau, float(np.asarray(data["epsilon"]).reshape(-1)[0]))
        return True

    def decode_action(self, action_id):
        n_rs = self.n_repair * self.n_strength
        destroy_idx = action_id // n_rs
        repair_idx = (action_id // self.n_strength) % self.n_repair
        strength_idx = action_id % self.n_strength
        return destroy_idx, repair_idx, strength_idx

    def select_action(self, state, tau_override=None):
        tau = self.softmax_tau if tau_override is None else float(tau_override)
        tau = min(self.softmax_tau_max, max(self.softmax_tau_min, tau))
        
        q_vals = self.Q[state]
        max_q = np.max(q_vals)
        exp_q = np.exp((q_vals - max_q) / tau)
        probs = exp_q / np.sum(exp_q)
        
        action_id = int(np.random.choice(self.n_actions, p=probs))
        mode = "softmax"

        destroy_idx, repair_idx, strength_idx = self.decode_action(action_id)
        return {
            "action_id": action_id,
            "destroy_idx": destroy_idx,
            "repair_idx": repair_idx,
            "strength_idx": strength_idx,
            "mode": mode,
            "q_value": float(self.Q[state, action_id]),
        }

    def update(self, state, action_id, reward, next_state, next_action_id=None):
        if self.update_rule == "sarsa" and next_action_id is not None:
            next_bootstrap = float(self.Q[next_state, next_action_id])
        else:
            next_bootstrap = float(np.max(self.Q[next_state]))

        td_target = reward + self.gamma * next_bootstrap
        td_error = td_target - self.Q[state, action_id]
        old_q = float(self.Q[state, action_id])
        self.Q[state, action_id] += self.alpha * td_error
        return {
            "td_target": float(td_target),
            "best_next": float(next_bootstrap),
            "td_error": float(td_error),
            "old_q": old_q,
            "new_q": float(self.Q[state, action_id]),
        }

    def decay_tau(self):
        self.softmax_tau = max(self.min_tau, self.softmax_tau * self.tau_decay)

    def set_tau(self, value):
        self.softmax_tau = max(self.min_tau, float(value))


class QLearningDiagnostics:
    """Diagnostics writer for RL runs."""

    ITERATION_FIELDS = ["dataset", "episode", "iteration", "state", "next_state", "reward_total"]
    OPERATOR_FIELDS = ["dataset", "episode", "state", "destroy_operator", "repair_operator", "count"]
    STATE_FIELDS = ["dataset", "episode", "state", "visit_count", "final_max_q"]
    Q_SNAPSHOT_FIELDS = ["dataset", "episode", "iteration", "state", "max_q", "mean_q", "var_q"]

    def __init__(self, dataset_name, episode=1):
        cfg = config.Q_DIAGNOSTICS_CONFIG
        self.enabled = bool(cfg.get("enabled", False))
        self.dataset_name = dataset_name
        self.episode = episode
        self.output_dir = cfg.get("output_dir", "results/q_diagnostics")
        self.q_snapshot_every = max(1, int(cfg.get("q_snapshot_every", 200)))
        self.q_snapshots = []

    def maybe_record_q_snapshot(self, iteration, selector):
        if not self.enabled or iteration % self.q_snapshot_every != 0:
            return
        for state in range(selector.n_states):
            self.q_snapshots.append({
                "dataset": self.dataset_name,
                "episode": self.episode,
                "iteration": iteration,
                "state": state,
                "max_q": float(np.max(selector.Q[state])),
                "mean_q": float(np.mean(selector.Q[state])),
                "var_q": float(np.var(selector.Q[state])),
            })

    def flush(self, selector):
        if not self.enabled:
            return {}
        os.makedirs(self.output_dir, exist_ok=True)
        dataset_stem = os.path.splitext(os.path.basename(self.dataset_name))[0]
        snapshot_path = os.path.join(self.output_dir, f"{dataset_stem}_ep{self.episode:02d}_q_snapshots.csv")
        self._write_csv(snapshot_path, self.Q_SNAPSHOT_FIELDS, self.q_snapshots)
        return {"q_snapshot_log": snapshot_path}

    @staticmethod
    def _write_csv(path, fieldnames, rows):
        with open(path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


class RLBaseALNS(BaseALNS):
    """Shared RL search loop for Q-learning and SARSA."""

    selector_class = QLearningOperatorSelector

    def __init__(self, dataset, selector=None, diagnostics=None, episode=1):
        super().__init__(dataset=dataset, elite_size=config.ALNS_Q_CONFIG["elite_size"])
        self.episode = episode
        self.best_gap_ratio_bins = [0.05]  # Close, Far
        self.stagnation_bins = config.ALNS_Q_CONFIG["stagnation_bins"]
        self.n_states = 72
        self.destroy_ops = ["random", "shaw", "worst", "neighbor_graph"]
        self.repair_ops = [greedy_insert, regret_insert, smart_regret_insert]
        self.destroy_strength = [0.15, 0.20, 0.25]
        self.selector = selector or self.selector_class(
            n_destroy=len(self.destroy_ops),
            n_repair=len(self.repair_ops),
            n_strength=len(self.destroy_strength),
            n_states=self.n_states,
        )
        self.diagnostics = diagnostics
        self.reject_streak = 0
        self.infeasible_streak = 0

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _classify_solution_context(self, solution):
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
            feasibility_bin = 0
        elif (
            len(report["duplicate_nodes"]) <= 1
            and len(report["missing_nodes"]) <= 1
            and len(report["extra_nodes"]) <= 1
            and total_tw_violation <= 1.0
            and max_util <= 105.0
        ):
            feasibility_bin = 1
        else:
            feasibility_bin = 2

        return {
            "feasibility_bin": feasibility_bin,
            "report": report,
        }

    @staticmethod
    def _constraint_severity(report):
        vessels = report["vessels"]
        total_tw_violation = sum(v["time_window_violation"] for v in vessels)
        max_capacity_over = 0.0
        for vessel in vessels:
            max_capacity_over = max(max_capacity_over, max(0.0, vessel["capacity_utilization_pct"] - 100.0))
        return float(
            len(report["duplicate_nodes"]) * 50.0
            + len(report["missing_nodes"]) * 50.0
            + len(report["extra_nodes"]) * 25.0
            + total_tw_violation * 10.0
            + max_capacity_over * 2.0
        )

    def _accept_candidate(self, current_solution, candidate, temperature, current_context=None, candidate_context=None):
        current_context = current_context or self._classify_solution_context(current_solution)
        candidate_context = candidate_context or self._classify_solution_context(candidate)

        current_feasibility = current_context["feasibility_bin"]
        candidate_feasibility = candidate_context["feasibility_bin"]

        if candidate_feasibility < current_feasibility:
            return True
        if candidate_feasibility > current_feasibility:
            if current_feasibility == 0:
                return False
            current_severity = self._constraint_severity(current_context["report"])
            candidate_severity = self._constraint_severity(candidate_context["report"])
            if candidate_severity >= current_severity:
                return False
            severity_gain = current_severity - candidate_severity
            probability = math.exp(-max(0.0, 0.5 - severity_gain / 100.0) / max(temperature, 1e-9))
            return random.random() < probability

        if candidate_feasibility > 0:
            current_severity = self._constraint_severity(current_context["report"])
            candidate_severity = self._constraint_severity(candidate_context["report"])
            if candidate_severity < current_severity:
                return True
            if candidate_severity > current_severity:
                return False

        return self.accept(candidate.cost, current_solution.cost, temperature)

    def _compute_state_features(self, solution, progress_ratio=0.0, stagnation_steps=0, best_gap_ratio=0.0, improved_flag=0):
        # s_best_gap: 0 (Close < 0.05), 1 (Far >= 0.05)
        s_best_gap = 0 if best_gap_ratio < 0.05 else 1
        
        # s_stagnation: 0 (Normal), 1 (Stagnating), 2 (Deep)
        s_stagnation = 2
        for idx, threshold in enumerate(self.stagnation_bins):
            if stagnation_steps < threshold:
                s_stagnation = idx
                break
                
        # s_improved: 0 (Reject), 1 (Accept), 2 (Feasible Recovery), 3 (Feasible Improve)
        s_improved = int(improved_flag)

        solution_context = self._classify_solution_context(solution)
        s_feasibility = solution_context["feasibility_bin"]

        # State index logic: 3 * 2 * 3 * 4 = 72 states
        state = (((s_stagnation * 2) + s_best_gap) * 3 + s_feasibility) * 4 + s_improved
        return {
            "state": int(state),
            "feasibility_bin": s_feasibility,
        }

    def _compute_reward(
        self,
        candidate,
        old_cost,
        accepted,
        candidate_is_feasible,
        current_is_feasible,
        improved_best_feasible,
        prev_best_feasible_cost,
        stagnation_steps,
    ):
        reward_cfg = config.Q_REWARD_CONFIG
        multiplier = reward_cfg.get("improvement_multiplier", 0.0)
        improvement_ratio = 0.0
        if math.isfinite(old_cost) and old_cost > 0:
            improvement_ratio = max(0.0, (old_cost - candidate.cost) / old_cost)

        if improved_best_feasible:
            best_improvement_ratio = 0.0
            if math.isfinite(prev_best_feasible_cost) and prev_best_feasible_cost > 0:
                best_improvement_ratio = max(
                    0.0,
                    (prev_best_feasible_cost - candidate.cost) / prev_best_feasible_cost,
                )
            reward = reward_cfg.get("global_best", 8.0) + (best_improvement_ratio * multiplier)
            improved_flag = 3
        elif candidate_is_feasible and not current_is_feasible:
            reward = reward_cfg.get("feasible_recovery", 3.0) + (improvement_ratio * multiplier)
            improved_flag = 2
        elif candidate_is_feasible and candidate.cost < old_cost:
            reward = reward_cfg.get("best_feasible_improved", reward_cfg.get("improved", 1.5))
            reward += improvement_ratio * multiplier
            improved_flag = 3
        elif accepted:
            if candidate_is_feasible:
                reward = reward_cfg.get("accepted", 0.2)
            else:
                reward = reward_cfg.get("accepted_infeasible", -0.4)
            improved_flag = 1
        else:
            reward = reward_cfg.get("rejected", -0.35)
            improved_flag = 0

        if not accepted and self.reject_streak >= 3:
            reward += reward_cfg.get("rejection_streak_penalty", -0.25)
        if not candidate_is_feasible and self.infeasible_streak >= 3:
            reward += reward_cfg.get("infeasible_streak_penalty", -0.3)
        if stagnation_steps >= self.stagnation_bins[-1]:
            reward += reward_cfg.get("deep_stagnation_penalty", -0.2)

        return float(reward), int(improved_flag)

    @staticmethod
    def _best_gap_ratio(current_cost, best_feasible_cost):
        if not math.isfinite(current_cost) or not math.isfinite(best_feasible_cost):
            return 1.0
        return float(max(0.0, (current_cost - best_feasible_cost) / max(abs(best_feasible_cost), 1.0)))

    def apply_destroy(self, op_name, solution, q, iteration=0, best_cost=float("inf")):
        if op_name == "random":
            return random_removal(solution, q)
        if op_name == "shaw":
            return shaw_removal(solution, self.dataset, q, self.relatedness_matrix)
        if op_name == "worst":
            return worst_removal(solution, self.dataset, evaluate_solution, q)
        if op_name == "route":
            return route_removal(solution)
        if op_name == "load_balanced":
            return load_balanced_removal(solution, self.dataset, q)
        if op_name == "distance":
            return distance_removal(solution, self.dataset, q)
        if op_name == "neighbor_graph":
            return neighbor_graph_removal(solution, self.dataset, self.neighbor_graph, q, best_cost)
        if op_name == "bad_edge":
            return bad_edge_removal(solution, self.dataset, q)
        raise ValueError(f"Unknown destroy operator: {op_name}")

    def solve(self, iterations=None, diagnostics_label=None, learn=True, selection_tau_override=None):
        if iterations is None:
            iterations = config.ALNS_Q_CONFIG["iterations"]
        t0 = time.time()
        solution = self.initial_solution()
        initial_solution = solution.copy()
        initial_cost = solution.cost
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        best_iter = 0
        elite_pool = []
        cost_history = []
        state_selection_counts = {}
        state_action_selection_counts = {}

        if solution_is_feasible(solution.routes, self.dataset):
            best_feasible_solution = solution.copy()
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)

        temperature = config.ALNS_Q_CONFIG["initial_temperature"]
        state = self._compute_state_features(solution)["state"]

        if self.diagnostics is None:
            dataset_name = getattr(self.dataset, "csv_filename", "dataset")
            self.diagnostics = QLearningDiagnostics(diagnostics_label or dataset_name, episode=self.episode)

        pending_selection = None
        for iteration in range(iterations):
            old_cost = solution.cost
            prev_best_feasible_cost = best_feasible_cost
            candidate = solution.copy()
            current_is_feasible = solution_is_feasible(solution.routes, self.dataset)

            if pending_selection is not None:
                selection = pending_selection
                pending_selection = None
            else:
                selection = self.selector.select_action(state, tau_override=selection_tau_override)

            action_id = selection["action_id"]
            action_key = (state, action_id)
            destroy_name = self.destroy_ops[selection["destroy_idx"]]
            repair_op = self.repair_ops[selection["repair_idx"]]
            strength = self.destroy_strength[selection["strength_idx"]]
            n_nodes = len(candidate.all_nodes())
            q = int(max(1, strength * n_nodes)) if n_nodes > 0 else 0

            removed = self.apply_destroy(destroy_name, candidate, q, iteration=iteration, best_cost=best_feasible_cost)
            candidate = repair_op(candidate, self.dataset, evaluate_solution, removed)
            evaluate_solution(candidate, self.dataset)

            candidate_context = self._classify_solution_context(candidate)
            candidate_is_feasible = candidate_context["feasibility_bin"] == 0
            improved_best_feasible = False
            if candidate_is_feasible:
                if candidate.cost < prev_best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    improved_best_feasible = True
                self._store_elite(elite_pool, candidate)

            accepted = False
            current_context = self._classify_solution_context(solution)
            if self._accept_candidate(
                solution,
                candidate,
                temperature,
                current_context=current_context,
                candidate_context=candidate_context,
            ):
                solution = candidate
                accepted = True

            if accepted and candidate_is_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

            self.reject_streak = 0 if accepted else self.reject_streak + 1
            self.infeasible_streak = 0 if candidate_is_feasible else self.infeasible_streak + 1

            reward, improved_flag = self._compute_reward(
                candidate=candidate,
                old_cost=old_cost,
                accepted=accepted,
                candidate_is_feasible=candidate_is_feasible,
                current_is_feasible=current_is_feasible,
                improved_best_feasible=improved_best_feasible,
                prev_best_feasible_cost=prev_best_feasible_cost,
                stagnation_steps=iteration - best_iter,
            )

            next_state = self._compute_state_features(
                solution,
                progress_ratio=(iteration + 1) / max(iterations, 1),
                stagnation_steps=iteration - best_iter,
                best_gap_ratio=self._best_gap_ratio(solution.cost, best_feasible_cost),
                improved_flag=improved_flag,
            )["state"]

            next_selection = None
            if self.selector.update_rule == "sarsa":
                next_selection = self.selector.select_action(next_state, tau_override=selection_tau_override)

            if learn:
                self.selector.update(
                    state,
                    action_id,
                    reward,
                    next_state,
                    next_action_id=None if next_selection is None else next_selection["action_id"],
                )

            state_selection_counts[state] = state_selection_counts.get(state, 0) + 1
            state_action_selection_counts[action_key] = state_action_selection_counts.get(action_key, 0) + 1
            self.diagnostics.maybe_record_q_snapshot(iteration, self.selector)

            if learn:
                self.selector.decay_tau()

            state = next_state
            pending_selection = next_selection
            temperature *= config.ALNS_Q_CONFIG["cooling_rate"]

            if iteration - best_iter >= config.ALNS_Q_CONFIG["restart_stagnation"]:
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    state = self._compute_state_features(solution)["state"]
                self.selector.set_tau(config.ALNS_Q_CONFIG.get("restart_tau", config.ALNS_Q_CONFIG.get("restart_epsilon", 0.15)))
                temperature = max(temperature, config.ALNS_Q_CONFIG["restart_temperature_floor"])
                best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            cost_history.append({
                "iteration": iteration,
                "time_elapsed": time.time() - t0,
                "cost": candidate.cost if candidate_is_feasible else float("inf"),
                "best_cost": best_feasible_cost,
                "destroy": destroy_name,
                "repair": repair_op.__name__,
                "strength": strength,
                "q": q,
            })

            if iteration % 50 == 0:
                print(f"{iteration} | best={best_feasible_cost:.2f} | {destroy_name} + {repair_op.__name__}")

        exec_time = time.time() - t0
        diagnostics_files = self.diagnostics.flush(self.selector)
        print("best feasible cost:", best_feasible_cost)

        if state_action_selection_counts:
            print("\n--- [ALNS-Q Debug Summary] ---")
            print(f"  Final Tau: {self.selector.softmax_tau:.4f}")
            print("  Top 5 Actions Used:")
            action_totals = {}
            for (_, act_id), count in state_action_selection_counts.items():
                action_totals[act_id] = action_totals.get(act_id, 0) + count
            for act_id, count in sorted(action_totals.items(), key=lambda x: x[1], reverse=True)[:5]:
                d_idx = act_id // 9
                r_idx = (act_id // 3) % 3
                s_idx = act_id % 3
                print(f"    [{count:4d} times] {self.destroy_ops[d_idx]} + {self.repair_ops[r_idx].__name__} (strength: {self.destroy_strength[s_idx]:.2f})")
            print("  State Visits Histogram (Top 5 States):")
            for st, count in sorted(state_selection_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"    State {st:2d}: {count:4d} times")
            print("--------------------------------\n")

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
