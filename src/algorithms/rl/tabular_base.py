"""Contextual RL-ALNS framework for state-aware operator selection."""

from __future__ import annotations

import os
import random
import time
from collections import deque
import math

import numpy as np

import config
from src.utils.fitness import route_constraint_report, solution_is_feasible
from src.utils.initialization import construct_initial_solution

from ..base_alns import BaseALNS
from src.operators.destroy import update_neighbor_graph
from ..evaluation import evaluate_solution
from .operator_utils import (
    TRAINVAL_STATE_COUNT,
    choose_destroy_q,
    compute_trainval_state,
    curated_actions,
    edge_diversity,
    route_edges,
    trainval_state_components,
)
from .operator_utils import neighbor_action_ids, scheduled_neighbor_enabled

ROUTE_DESTROY_NAMES = {"route_removal", "weak_route_removal"}


class QLearningOperatorSelector:
    """Tabular softmax selector for the train/validation/test RL-ALNS."""

    def __init__(
        self,
        n_states=12,
        n_actions=20,
        alpha=config.Q_LEARNING_CONFIG.get("alpha", 0.1),
        gamma=config.Q_LEARNING_CONFIG.get("gamma", 0.2),
        tau_start=1.5,
        tau_end=0.5,
        tau_decay=None,
        q_init=0.0,
        eligibility_lambda=config.Q_LEARNING_CONFIG.get("eligibility_lambda", 0.55),
        n_destroy=None,
        n_repair=None,
        n_strength=None,
        **kwargs,
    ):
        if n_actions is None and n_destroy is not None and n_repair is not None and n_strength is not None:
            n_actions = int(n_destroy) * int(n_repair) * int(n_strength)
        n_actions = int(n_actions)
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.tau_start = tau_start
        self.tau = tau_start
        self.tau_min = tau_end
        self.tau_decay = tau_decay or 0.9995
        self.q_init = q_init
        self.eligibility_lambda = float(eligibility_lambda or 0.0)

        self.Q = np.ones((n_states, n_actions)) * q_init
        self.visits = np.zeros((n_states, n_actions), dtype=int)
        self.sum_rewards = np.zeros((n_states, n_actions), dtype=float)
        self.traces = np.zeros((n_states, n_actions), dtype=float)

    def reset_traces(self):
        self.traces.fill(0.0)

    @property
    def softmax_tau(self):
        return self.tau

    @softmax_tau.setter
    def softmax_tau(self, value):
        self.tau = float(value)

    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(path, Q=self.Q, visits=self.visits, sum_rewards=self.sum_rewards, tau=np.array([self.tau], dtype=float))

    def load(self, path):
        if not os.path.exists(path):
            self.Q = np.ones((self.n_states, self.n_actions)) * self.q_init
            self.visits = np.zeros((self.n_states, self.n_actions), dtype=int)
            self.sum_rewards = np.zeros((self.n_states, self.n_actions), dtype=float)
            self.reset_traces()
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
            self.reset_traces()
            return True
        return False

    def select_action(self, state, explore_p=0.0):
        if random.random() < explore_p:
            action_id = random.randrange(self.n_actions)
            return {"action_id": action_id, "mode": "forced_explore", "q_value": float(self.Q[state, action_id]), "tau": self.tau}
        q_vals = self.Q[state]
        exp_q = np.exp((q_vals - np.max(q_vals)) / max(self.tau, 1e-6))
        probs = exp_q / np.sum(exp_q)
        action_id = int(np.random.choice(self.n_actions, p=probs))
        return {"action_id": action_id, "mode": "softmax", "q_value": float(self.Q[state, action_id]), "tau": self.tau}

    def update(self, state, action_id, reward, next_state):
        self.visits[state, action_id] += 1
        self.sum_rewards[state, action_id] += reward
        best_next = float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action_id]
        if self.eligibility_lambda > 0.0:
            self.traces[state, action_id] += 1.0
            self.Q += self.alpha * td_error * self.traces
            self.traces *= self.gamma * self.eligibility_lambda
        else:
            self.Q[state, action_id] += self.alpha * td_error
        return float(td_error)

    def decay_tau(self):
        self.tau = max(self.tau_min, self.tau * self.tau_decay)

    def set_tau(self, value):
        self.tau = max(self.tau_min, float(value))


class QLearningDiagnostics:
    def __init__(self, dataset_name, episode=1):
        self.dataset_name = dataset_name
        self.episode = episode

    def maybe_record_q_snapshot(self, iteration, selector):
        return None

    def flush(self, selector):
        return {}


class RLBaseALNS(BaseALNS):
    selector_class = QLearningOperatorSelector

    def __init__(self, dataset, selector=None, diagnostics=None, episode=1):
        super().__init__(dataset=dataset, elite_size=config.ALNS_Q_CONFIG.get("elite_size", 5))
        self.episode = episode
        self.n_states = TRAINVAL_STATE_COUNT
        self.actions = curated_actions()
        self.n_actions = len(self.actions)
        self._neighbor_action_ids = set(neighbor_action_ids(self.actions))
        # Backward compatibility for existing training/evaluation services.
        self.destroy_ops = [a[1] for a in self.actions]
        self.repair_ops = [a[2] for a in self.actions]
        self.destroy_strength = [1.0]
        self.selector = selector or self.selector_class(n_states=self.n_states, n_actions=self.n_actions)
        self.diagnostics = diagnostics

    def initial_solution(self):
        return construct_initial_solution(self.dataset, evaluate_solution)

    def _choose_destroy_q(self):
        n = len(self.dataset.debris_indices)
        return choose_destroy_q(n)

    def _apply_destroy(self, destroy_op, candidate, q, best_feasible_cost):
        name = destroy_op.__name__
        if name == "weak_route_removal":
            return destroy_op(candidate, self.dataset)
        if name == "route_removal":
            return destroy_op(candidate)
        if name == "neighbor_graph_removal":
            return destroy_op(candidate, self.dataset, self.neighbor_graph, q, best_feasible_cost)
        if name == "shaw_removal":
            return destroy_op(candidate, self.dataset, q, self.relatedness_matrix)
        if name in {"worst_removal", "fuel_marginal_removal"}:
            return destroy_op(candidate, self.dataset, evaluate_solution, q)
        if name in {
            "load_balanced_removal",
            "temporal_outlier_removal",
            "time_window_conflict_removal",
            "bad_edge_removal",
            "boundary_removal",
            "feasibility_repair_removal",
            "random_removal",
        }:
            return destroy_op(candidate, self.dataset, q) if name != "random_removal" else destroy_op(candidate, q)
        return destroy_op(candidate, q)

    def _compute_reward(
        self,
        old_cost,
        candidate_cost,
        accepted,
        candidate_feasible,
        improved_best_feasible,
        old_routes,
        env_routes,
        removed_count,
        infeasible_bridge_accepted=False,
        recovered_feasibility=False,
        repeated_signature=False,
        stagnation_steps=0,
        violation_progress=0.0,
        candidate_over_ratio=0.0,
        candidate_tw_hours=0.0,
        bridge_quality=0.0,
        old_feasible=True,
        compact_class="not_compact",
    ):
        reward = 0.0
        delta = (old_cost - candidate_cost) / max(abs(old_cost), 1e-9)
        if old_feasible:
            reward += float(np.clip(25.0 * delta, -2.0, 2.0))
        else:
            reward += float(np.clip(8.0 * delta, -1.0, 1.0))
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in env_routes if r)
        vessel_delta = old_used - new_used
        vessel_drop_reward = float(config.ALNS_Q_CONFIG.get("vessel_drop_reward", 2.8))
        vessel_increase_penalty = float(config.ALNS_Q_CONFIG.get("vessel_increase_penalty", 1.0))
        if vessel_delta > 0:
            if candidate_feasible:
                reward += (vessel_drop_reward + 0.8) * vessel_delta
            elif accepted:
                reward += 0.35 * vessel_drop_reward * vessel_delta
        elif vessel_delta < 0:
            reward -= vessel_increase_penalty * abs(vessel_delta)
        if compact_class == "compact_good":
            reward += 0.75
        elif compact_class == "compact_feasible_expensive":
            reward -= 0.35
        elif compact_class in {"compact_bridge_light", "compact_bridge"}:
            reward += 0.35
        elif compact_class == "compact_medium":
            reward -= 0.35
        elif compact_class == "compact_dirty":
            reward -= 1.25
        if candidate_feasible and improved_best_feasible:
            reward += 8.0
        if recovered_feasibility:
            reward += 1.6
        if accepted and candidate_feasible:
            if improved_best_feasible or candidate_cost < old_cost:
                reward += 0.2
            else:
                reward -= 0.08
        elif accepted and not candidate_feasible:
            reward -= 0.25
            if infeasible_bridge_accepted:
                reward += 0.90
                max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
                max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
                over_quality = max(0.0, 1.0 - candidate_over_ratio / max(max_over, 1e-9))
                tw_quality = max(0.0, 1.0 - candidate_tw_hours / max(max_tw, 1e-9))
                reward += 0.25 * over_quality + 0.25 * tw_quality
                if bridge_quality <= 1.0:
                    reward += 0.35 * (1.0 - bridge_quality)
                else:
                    reward -= min(0.75, 0.20 * (bridge_quality - 1.0))
            if violation_progress > 0.0:
                reward += min(1.8, 0.90 * violation_progress)
            elif violation_progress < -0.05:
                reward -= 0.35
        else:
            reward -= 0.35
        fleet_count = len(getattr(self.dataset, "fleets", []))
        if (
            fleet_count > 0
            and new_used < fleet_count
            and old_used == new_used
            and accepted
            and candidate_feasible
            and candidate_cost < old_cost
        ):
            reward += 0.45
        if accepted:
            ediv = edge_diversity(old_routes, env_routes)
            if ediv < 0.05 and removed_count >= 4:
                reward -= 0.3
            if ediv >= 0.20 and stagnation_steps >= config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))[1]:
                reward += 0.35
            if repeated_signature and not improved_best_feasible:
                reward -= 1.0
        clip_low = float(config.ALNS_Q_CONFIG.get("reward_clip_low", -6.0))
        clip_high = float(config.ALNS_Q_CONFIG.get("reward_clip_high", 12.0))
        return float(np.clip(reward, clip_low, clip_high))

    def _soft_infeasible_metrics(self, routes, report=None):
        report = report if report is not None else route_constraint_report(routes, self.dataset)
        total_over = 0.0
        total_cap = 0.0
        total_tw = 0.0
        for vessel in report["vessels"]:
            if vessel.get("service_points", 0) <= 0:
                continue
            cap = max(0.0, vessel["capacity"])
            load = vessel["load"]
            total_over += max(0.0, load - cap)
            total_cap += cap
            total_tw += max(0.0, vessel["time_window_violation"])
        over_ratio = (total_over / max(1e-9, total_cap)) if total_cap > 0 else 1.0
        return over_ratio, total_tw

    def _compact_candidate_class(
        self,
        old_routes,
        candidate_routes,
        candidate_feasible,
        candidate_cost,
        old_cost,
        over_ratio,
        tw_hours,
    ):
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return "not_compact"
        if not math.isfinite(candidate_cost):
            return "compact_dirty"
        if candidate_feasible:
            relax = float(config.ALNS_Q_CONFIG.get("compact_accept_relax", 1.08))
            if candidate_cost <= old_cost * relax:
                return "compact_good"
            return "compact_feasible_expensive"
        soft_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
        soft_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
        if over_ratio <= soft_over and tw_hours <= soft_tw:
            return "compact_bridge_light"
        max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
        max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
        if over_ratio <= max_over and tw_hours <= max_tw:
            return "compact_bridge"
        if over_ratio <= max_over * 1.75 and tw_hours <= max_tw * 1.75:
            return "compact_medium"
        return "compact_dirty"

    def _is_soft_infeasible_after_drop(self, old_routes, candidate_routes, over_ratio=None, tw_hours=None):
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        if over_ratio is None or tw_hours is None:
            over_ratio, tw_hours = self._soft_infeasible_metrics(candidate_routes)
        max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
        max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
        return (over_ratio <= max_over) and (tw_hours <= max_tw)

    def _is_strategic_bridge_candidate(self, old_routes, candidate_routes, candidate_cost, over_ratio, tw_hours):
        old_used = sum(1 for r in old_routes if r)
        new_used = sum(1 for r in candidate_routes if r)
        if new_used >= old_used:
            return False
        if not math.isfinite(candidate_cost):
            return False
        max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
        max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
        return over_ratio <= max_over and tw_hours <= max_tw

    def _accept_strategic_bridge(self, candidate_cost, old_cost, temperature):
        prob = float(config.ALNS_Q_CONFIG.get("strategic_bridge_accept_prob", 0.75))
        if candidate_cost <= old_cost:
            return True
        if random.random() < max(0.0, min(1.0, prob)):
            return True
        bridge_temp = max(
            temperature * float(config.ALNS_Q_CONFIG.get("strategic_infeasible_temp_mult", 2.0)),
            config.ALNS_Q_CONFIG.get("restart_temperature_floor", 100.0),
        )
        return self.accept(candidate_cost, old_cost, bridge_temp)

    def solve(
        self,
        iterations=None,
        diagnostics_label=None,
        learn=True,
        selection_tau_override=None,
        q_autosave_path=None,
        q_autosave_every=None,
        **kwargs,
    ):
        if iterations is None:
            iterations = config.ALNS_Q_CONFIG.get("iterations", 25000)
        log_every = max(1, int(getattr(config, "RL_PROGRESS_LOG_EVERY", 500)))
        if learn and self.selector.tau_start > self.selector.tau_min:
            decay = (self.selector.tau_min / self.selector.tau_start) ** (1.0 / max(1, iterations))
            self.selector.tau_decay = decay
            self.selector.tau = self.selector.tau_start
        if hasattr(self.selector, "reset_traces"):
            self.selector.reset_traces()
        if selection_tau_override is not None:
            self.selector.set_tau(float(selection_tau_override))

        t0 = time.time()
        solution = self.initial_solution()
        evaluate_solution(solution, self.dataset)
        initial_solution = solution.copy()
        initial_cost = solution.cost
        best_feasible_solution = None
        best_feasible_cost = float("inf")
        best_iter = 0
        elite_pool = []
        cost_history = []
        recent_actions = deque(maxlen=50)
        current_feasible = solution_is_feasible(solution.routes, self.dataset)
        soft_repair_steps = 0
        soft_anchor = None
        if current_feasible:
            best_feasible_solution = solution.copy()
            best_feasible_cost = solution.cost
            self._store_elite(elite_pool, solution)
        temperature = config.ALNS_Q_CONFIG.get("initial_temperature", 1000.0)
        state = compute_trainval_state(0, solution.routes, solution.routes, self.dataset)
        recent_signatures = deque(maxlen=int(config.ALNS_Q_CONFIG.get("signature_window", 80)))
        recent_signature_set = set()
        compact_refine_steps = 0

        if self.diagnostics is None:
            dataset_name = getattr(self.dataset, "csv_filename", "dataset")
            self.diagnostics = QLearningDiagnostics(diagnostics_label or dataset_name, episode=self.episode)

        for iteration in range(iterations):
            old_cost = solution.cost
            old_routes = [r[:] for r in solution.routes]
            old_edges = route_edges(old_routes)
            original_routes = {node: ri for ri, route in enumerate(old_routes) for node in route}
            prev_best_feasible_cost = best_feasible_cost
            stagnation = iteration - best_iter

            explore_p = 0.0
            if len(recent_actions) == recent_actions.maxlen:
                counts = {}
                for a in recent_actions:
                    counts[a] = counts.get(a, 0) + 1
                max_ratio = max(counts.values()) / len(recent_actions)
                if max_ratio > 0.60:
                    explore_p = 0.05 + 0.20 * max_ratio

            selection = self.selector.select_action(state, explore_p=explore_p)
            action_id = selection["action_id"]
            has_feasible = current_feasible or (best_feasible_solution is not None)
            has_neighbor_data = np.isfinite(self.neighbor_graph).any()
            if not scheduled_neighbor_enabled(iteration, iterations):
                probe_prob = float(getattr(config, "RL_NEIGHBOR_EARLY_PROBE_PROB", 0.08))
                if self._neighbor_action_ids and has_neighbor_data and random.random() < probe_prob:
                    action_id = random.choice(sorted(self._neighbor_action_ids))
                    selection["mode"] = "early_neighbor_probe"
                elif action_id in self._neighbor_action_ids:
                    non_neighbor = [idx for idx in range(self.n_actions) if idx not in self._neighbor_action_ids]
                    if non_neighbor:
                        action_id = random.choice(non_neighbor)
            elif (action_id in self._neighbor_action_ids) and (not has_neighbor_data):
                non_neighbor = [idx for idx in range(self.n_actions) if idx not in self._neighbor_action_ids]
                if non_neighbor:
                    action_id = random.choice(non_neighbor)
            if compact_refine_steps > 0:
                preferred_refine = {
                    "shaw+regret2",
                    "boundary+regret2",
                    "neighbor_graph+regret2",
                    "tw_conflict+regret2",
                    "bad_edge+regret2",
                    "feas_repair+regret2",
                }
                refine_ids = [
                    idx for idx, (name, _, _) in enumerate(self.actions)
                    if name in preferred_refine
                    and (
                        idx not in self._neighbor_action_ids
                        or (scheduled_neighbor_enabled(iteration, iterations) and has_neighbor_data)
                    )
                ]
                current_name, current_destroy, current_repair = self.actions[action_id]
                should_refine = (
                    current_destroy.__name__ in ROUTE_DESTROY_NAMES
                    or current_destroy.__name__ == "load_balanced_removal"
                    or current_repair.__name__ in {"structural_regret3_insert", "fuel_regret_insert"}
                )
                if refine_ids and should_refine and random.random() < 0.75:
                    action_id = random.choice(refine_ids)
                    selection["mode"] = "compact_refine_window"
            if not has_feasible and self.actions[action_id][1].__name__ in ROUTE_DESTROY_NAMES:
                non_route = [
                    idx for idx, (_, destroy_op, _) in enumerate(self.actions)
                    if destroy_op.__name__ not in ROUTE_DESTROY_NAMES
                ]
                if non_route:
                    action_id = random.choice(non_route)
            _, compaction_state, _, _, _ = trainval_state_components(state)
            if compaction_state == 2 and self.actions[action_id][1].__name__ in ROUTE_DESTROY_NAMES:
                refine_ids = [
                    idx for idx, (_, destroy_op, _) in enumerate(self.actions)
                    if destroy_op.__name__ not in ROUTE_DESTROY_NAMES
                ]
                if refine_ids:
                    action_id = random.choice(refine_ids)
                    selection["mode"] = "post_compact_refine"
            action_name, destroy_op, repair_op = self.actions[action_id]
            recent_actions.append(action_id)

            candidate = solution.copy()
            q_val = self._choose_destroy_q()
            _, compaction_state, pressure_state, _, _ = trainval_state_components(state)
            if compaction_state == 0:
                q_val += 1
            elif compaction_state == 2:
                q_val -= 1
            if pressure_state == 2:
                q_val -= 1
            q_min = max(4, getattr(config, "DESTROY_Q_MIN_ABS", 5))
            q_max = min(len(self.dataset.debris_indices), max(q_min, getattr(config, "DESTROY_Q_MAX_ABS", 9)))
            q_val = max(q_min, min(q_max, q_val))
            if destroy_op.__name__ == "boundary_removal":
                q_val = max(4, min(7, q_val))
            if destroy_op.__name__ == "load_balanced_removal":
                q_val = max(3, min(6, q_val))
            if destroy_op.__name__ == "route_pair_tail_removal":
                q_val = max(4, min(6, q_val))
            if destroy_op.__name__ == "feasibility_repair_removal":
                q_val = max(2, min(5, q_val))

            removed = self._apply_destroy(destroy_op, candidate, q_val, best_feasible_cost)
            self._prepare_repair_context(solution, candidate, removed, destroy_op.__name__)

            candidate = repair_op(
                candidate,
                self.dataset,
                evaluate_solution,
                removed,
                original_routes=original_routes,
                old_edges=old_edges,
                old_cost=old_cost,
            )
            evaluate_solution(candidate, self.dataset)
            candidate_feasible = solution_is_feasible(candidate.routes, self.dataset)
            old_report = route_constraint_report(old_routes, self.dataset)
            candidate_report = route_constraint_report(candidate.routes, self.dataset)
            old_over_ratio, old_tw_hours = self._soft_infeasible_metrics(old_routes, report=old_report)
            candidate_over_ratio, candidate_tw_hours = self._soft_infeasible_metrics(candidate.routes, report=candidate_report)
            old_violation_score = old_tw_hours + 20.0 * old_over_ratio
            candidate_violation_score = candidate_tw_hours + 20.0 * candidate_over_ratio
            violation_progress = old_violation_score - candidate_violation_score
            max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
            max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
            bridge_quality = (
                candidate_over_ratio / max(max_over, 1e-9)
                + candidate_tw_hours / max(max_tw, 1e-9)
            )

            improved_best_feasible = False
            if candidate_feasible:
                if candidate.cost < prev_best_feasible_cost:
                    best_feasible_solution = candidate.copy()
                    best_feasible_cost = candidate.cost
                    best_iter = iteration
                    improved_best_feasible = True
                self._store_elite(elite_pool, candidate)

            old_used = sum(1 for r in old_routes if r)
            new_used = sum(1 for r in candidate.routes if r)
            vessel_drop = new_used < old_used
            compact_class = self._compact_candidate_class(
                old_routes,
                candidate.routes,
                candidate_feasible,
                candidate.cost,
                old_cost,
                candidate_over_ratio,
                candidate_tw_hours,
            )
            compact_accept_relax = float(config.ALNS_Q_CONFIG.get("compact_accept_relax", 1.08))
            infeasible_bridge_accepted = False
            current_feasible_before = current_feasible
            recovered_feasibility = (not current_feasible) and candidate_feasible

            if candidate_feasible and not current_feasible:
                accepted = True
            elif current_feasible and not candidate_feasible:
                if self._is_soft_infeasible_after_drop(
                    old_routes,
                    candidate.routes,
                    over_ratio=candidate_over_ratio,
                    tw_hours=candidate_tw_hours,
                ):
                    accepted = True
                    if soft_repair_steps == 0:
                        soft_anchor = solution.copy()
                    soft_repair_steps += 1
                    infeasible_bridge_accepted = True
                elif self._is_strategic_bridge_candidate(
                    old_routes,
                    candidate.routes,
                    candidate.cost,
                    candidate_over_ratio,
                    candidate_tw_hours,
                ):
                    accepted = self._accept_strategic_bridge(candidate.cost, old_cost, temperature)
                    if accepted:
                        if soft_repair_steps == 0:
                            soft_anchor = solution.copy()
                        soft_repair_steps += 1
                        infeasible_bridge_accepted = True
                else:
                    accepted = False
            elif candidate_feasible and vessel_drop and candidate.cost <= old_cost * compact_accept_relax:
                accepted = True
            elif (not current_feasible) and (not candidate_feasible) and soft_repair_steps > 0:
                over_ratio, tw_hours = candidate_over_ratio, candidate_tw_hours
                max_over = float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
                max_tw = float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
                if (over_ratio <= max_over) and (tw_hours <= max_tw):
                    accepted = (
                        violation_progress >= -0.02
                        or candidate.cost < old_cost
                        or edge_diversity(old_routes, candidate.routes) >= 0.12
                    )
                    if accepted:
                        soft_repair_steps += 1
                        infeasible_bridge_accepted = True
                elif self._is_strategic_bridge_candidate(
                    old_routes,
                    candidate.routes,
                    candidate.cost,
                    candidate_over_ratio,
                    candidate_tw_hours,
                ) and (candidate.cost < old_cost or self._accept_strategic_bridge(candidate.cost, old_cost, temperature)):
                    accepted = True
                    soft_repair_steps += 1
                    infeasible_bridge_accepted = True
                else:
                    accepted = False
            else:
                accepted = self.accept(candidate.cost, old_cost, max(temperature, 1e-9))

            candidate_routes = [r[:] for r in candidate.routes]
            route_sig = tuple(sorted(tuple(route) for route in candidate_routes if route))
            repeated_signature = route_sig in recent_signature_set
            if accepted:
                solution = candidate
                current_feasible = candidate_feasible
                env_routes = candidate_routes
                env_report = candidate_report
                if route_sig not in recent_signature_set:
                    recent_signatures.append(route_sig)
                    recent_signature_set.add(route_sig)
                    if len(recent_signatures) == recent_signatures.maxlen:
                        recent_signature_set = set(recent_signatures)
                if candidate_feasible:
                    soft_repair_steps = 0
                    soft_anchor = None
                if compact_class == "compact_good":
                    compact_refine_steps = int(config.ALNS_Q_CONFIG.get("compact_refine_steps", 250))
                elif compact_refine_steps > 0:
                    compact_refine_steps -= 1
            else:
                env_routes = old_routes
                env_report = old_report
                if compact_refine_steps > 0:
                    compact_refine_steps -= 1

            if accepted and candidate_feasible and candidate.cost <= 1.05 * best_feasible_cost:
                update_neighbor_graph(self.neighbor_graph, candidate, candidate.cost)

            next_stagnation = max(0, iteration + 1 - best_iter)
            next_state = compute_trainval_state(next_stagnation, old_routes, env_routes, self.dataset, report=env_report)
            reward = self._compute_reward(
                old_cost,
                candidate.cost,
                accepted,
                candidate_feasible,
                improved_best_feasible,
                old_routes,
                env_routes,
                len(removed),
                infeasible_bridge_accepted=infeasible_bridge_accepted,
                recovered_feasibility=recovered_feasibility,
                repeated_signature=repeated_signature,
                stagnation_steps=stagnation,
                violation_progress=violation_progress,
                candidate_over_ratio=candidate_over_ratio,
                candidate_tw_hours=candidate_tw_hours,
                bridge_quality=bridge_quality,
                old_feasible=current_feasible_before,
                compact_class=compact_class,
            )

            if learn:
                self.selector.update(state, action_id, reward, next_state)
                self.selector.decay_tau()
                if (
                    q_autosave_path
                    and q_autosave_every
                    and q_autosave_every > 0
                    and (iteration + 1) % int(q_autosave_every) == 0
                    and hasattr(self.selector, "save")
                ):
                    self.selector.save(q_autosave_path)
                    print(f"    [RL-Train] autosaved Q-table at iter {iteration + 1}: {q_autosave_path}")

            cost_history.append({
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
                "cost": candidate.cost if candidate_feasible else float("inf"),
                "best_cost": best_feasible_cost,
                "best_before": prev_best_feasible_cost,
                "best_after": best_feasible_cost,
                "improved_best": improved_best_feasible,
                "delta_cost": old_cost - candidate.cost if candidate_feasible else float("-inf"),
                "best_delta": (
                    prev_best_feasible_cost - best_feasible_cost
                    if improved_best_feasible and np.isfinite(prev_best_feasible_cost)
                    else 0.0
                ),
                "edge_diversity": edge_diversity(old_routes, env_routes),
                "q": q_val,
                "removed_count": len(removed),
                "new_state": next_state,
                "old_used_vessels": old_used,
                "candidate_used_vessels": new_used,
                "env_used_vessels": sum(1 for r in env_routes if r),
                "vessel_delta": old_used - new_used,
                "vessel_drop": vessel_drop,
                "candidate_over_ratio": candidate_over_ratio,
                "candidate_tw_violation_h": candidate_tw_hours,
                "old_violation_score": old_violation_score,
                "candidate_violation_score": candidate_violation_score,
                "violation_progress": violation_progress,
                "bridge_quality": bridge_quality,
                "compact_class": compact_class,
                "compact_refine_steps": compact_refine_steps,
                "infeasible_bridge_accepted": infeasible_bridge_accepted,
                "soft_bridge_accepted": (
                    accepted
                    and (not candidate_feasible)
                    and vessel_drop
                    and candidate_over_ratio <= float(config.ALNS_Q_CONFIG.get("soft_infeasible_overload_ratio", 0.02))
                    and candidate_tw_hours <= float(config.ALNS_Q_CONFIG.get("soft_infeasible_tw_hours", 0.30))
                ),
                "recovered_feasibility": recovered_feasibility,
                "repeated_signature": repeated_signature,
                "soft_repair_steps": soft_repair_steps,
                "time_elapsed": time.time() - t0,
            })

            state = next_state
            temperature *= config.ALNS_Q_CONFIG.get("cooling_rate", 0.999)

            max_soft_steps = int(config.ALNS_Q_CONFIG.get("soft_infeasible_max_steps", 30))
            if soft_repair_steps > max_soft_steps and not current_feasible:
                if best_feasible_solution is not None:
                    solution = best_feasible_solution.copy()
                    current_feasible = True
                elif soft_anchor is not None:
                    solution = soft_anchor.copy()
                    current_feasible = solution_is_feasible(solution.routes, self.dataset)
                soft_repair_steps = 0
                soft_anchor = None
                compact_refine_steps = 0
                state = compute_trainval_state(0, solution.routes, solution.routes, self.dataset)

            if iteration - best_iter >= config.ALNS_Q_CONFIG.get("restart_stagnation", 2000):
                restarted = self._restart_from_elite(elite_pool)
                if restarted is not None:
                    solution = restarted
                    current_feasible = solution_is_feasible(solution.routes, self.dataset)
                    state = compute_trainval_state(0, solution.routes, solution.routes, self.dataset)
                    soft_repair_steps = 0
                    soft_anchor = None
                    compact_refine_steps = 0
                self.selector.set_tau(max(self.selector.tau, 1.0))
                temperature = max(temperature, config.ALNS_Q_CONFIG.get("restart_temperature_floor", 100.0))
                best_iter = iteration

            if iteration > 0 and iteration % 500 == 0:
                self.neighbor_graph *= 0.995

            if ((iteration + 1) % log_every == 0) or (iteration == iterations - 1):
                used_vessels = sum(1 for r in solution.routes if r)
                best_txt = f"{best_feasible_cost:.2f}" if best_feasible_solution is not None else "inf"
                print(
                    f"    [RL-Train] iter {iteration + 1}/{iterations} | "
                    f"curr={solution.cost:.2f} | best={best_txt} | "
                    f"feasible={current_feasible} | used={used_vessels}"
                )

        exec_time = time.time() - t0
        diagnostics_files = self.diagnostics.flush(self.selector)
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
