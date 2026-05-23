from __future__ import annotations

import random

import config
from src.utils.fitness import route_constraint_report

from src.operators.destroy import (
    bad_edge_removal,
    boundary_removal,
    feasibility_repair_removal,
    load_balanced_removal,
    neighbor_graph_removal,
    random_removal,
    route_pair_tail_removal,
    shaw_removal,
    time_window_conflict_removal,
    weak_route_removal,
)
from src.operators.repair import (
    fuel_regret_insert,
    regret_insert,
    route_elimination_chain_insert,
    structural_regret3_insert,
    temporal_corridor_regret,
)


def route_edges(routes):
    edges = set()
    for route_idx, route in enumerate(routes):
        if not route:
            continue
        prev = 0
        for node in route:
            edges.add((route_idx, prev, node))
            prev = node
        edges.add((route_idx, prev, 0))
    return edges


def topology_edges(routes):
    """Route-index-free directed edges used for real topology diversity.

    Fleet index matters for cost/feasibility, but rewarding diversity from a
    pure route-index move encourages fake exploration. Keep route_edges() for
    repair context; use this function for anti-return/diversity signals.
    """
    edges = set()
    for route in routes:
        if not route:
            continue
        prev = 0
        for node in route:
            edges.add((prev, node))
            prev = node
        edges.add((prev, 0))
    return edges


def edge_diversity(old_routes, new_routes):
    old_e = topology_edges(old_routes)
    new_e = topology_edges(new_routes)
    if not old_e and not new_e:
        return 0.0
    return 1.0 - len(old_e & new_e) / max(1, len(old_e | new_e))


def stagnation_bin(stagnation_steps):
    b1, b2 = config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))
    if stagnation_steps <= b1:
        return 0
    if stagnation_steps <= b2:
        return 1
    return 2


def _route_stats(routes, dataset):
    used_routes = [r for r in routes if r]
    used_vessels = len(used_routes)
    if not used_routes:
        return {
            "used_vessels": 0,
            "min_load_ratio": 0.0,
            "max_load_ratio": 0.0,
            "avg_slack": 0.0,
        }

    min_load_ratio = float("inf")
    max_load_ratio = 0.0
    total_slack = 0.0
    slack_count = 0
    total_load_ratio = 0.0
    route_count = 0
    for route_idx, route in enumerate(routes):
        if not route:
            continue
        fleet = dataset.fleets[min(route_idx, len(dataset.fleets) - 1)]
        cap = max(fleet["capacity_tons"], 1e-9)
        speed = max(fleet["speed_kmh"], 1e-9)
        load = sum(dataset.weights[node] for node in route)
        ratio = load / cap
        min_load_ratio = min(min_load_ratio, ratio)
        max_load_ratio = max(max_load_ratio, ratio)
        total_load_ratio += ratio
        route_count += 1

        time_cursor = float(getattr(config, "WORK_START_TIME", 8.0))
        prev = "depot"
        for node in route:
            dist = dataset.dist_depot_to_point(node) if prev == "depot" else dataset.dist_point_to_point(prev, node)
            arrival = time_cursor + dist / speed
            tw_start = dataset.tw_start[node]
            tw_end = dataset.tw_end[node]
            effective = max(arrival, tw_start)
            total_slack += max(0.0, tw_end - effective)
            slack_count += 1
            time_cursor = effective + dataset.service_times[node]
            prev = node
    avg_slack = (total_slack / slack_count) if slack_count > 0 else 0.0
    return {
        "used_vessels": used_vessels,
        "min_load_ratio": min_load_ratio if min_load_ratio != float("inf") else 0.0,
        "max_load_ratio": max_load_ratio,
        "avg_load_ratio": total_load_ratio / max(1, route_count),
        "avg_slack": avg_slack,
    }


ONLINE_STATE_COUNT = 3 * 3 * 3


def consolidation_bin(routes, dataset):
    stats = _route_stats(routes, dataset)
    if stats["used_vessels"] < 2:
        return 0
    fleet_count = len(getattr(dataset, "fleets", [])) if dataset is not None else stats["used_vessels"]
    tiny_route = any(len(route) <= 5 for route in routes if route)
    weak_route = (
        stats["min_load_ratio"] <= 0.68
        or stats.get("avg_load_ratio", 0.0) <= 0.76
        or (tiny_route and stats["min_load_ratio"] <= 0.82)
    )
    if weak_route:
        return 1
    if fleet_count > 0 and stats["used_vessels"] < fleet_count:
        # Already structurally compact and no obvious weak route remains.
        return 2
    return 0


def _pressure_metrics(report):
    total_over = 0.0
    total_cap = 0.0
    total_tw = 0.0
    for vessel in report["vessels"]:
        if vessel.get("service_points", 0) <= 0:
            continue
        cap = max(0.0, vessel["capacity"])
        total_cap += cap
        total_over += max(0.0, vessel["load"] - cap)
        total_tw += max(0.0, vessel["time_window_violation"])
    over_ratio = total_over / max(1e-9, total_cap) if total_cap > 0 else 0.0
    return over_ratio, total_tw


def pressure_bin(routes, dataset, report=None):
    if dataset is not None:
        report = report if report is not None else route_constraint_report(routes, dataset)
        over_ratio, total_tw = _pressure_metrics(report)
        if over_ratio > 1e-9 or total_tw > 1e-9:
            max_over = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
            max_tw = float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
            if over_ratio <= max_over and total_tw <= max_tw:
                return 2
            return 1
    stats = _route_stats(routes, dataset)
    # A route close to capacity is normal in good solutions. Mark pressure only
    # when the feasible solution is genuinely tight; otherwise most good states
    # collapse into the same pressure bucket and the selector cannot separate
    # local refinement from real feasibility risk.
    high_util = stats["max_load_ratio"] >= 0.985
    low_slack = stats["avg_slack"] <= 0.35
    return 1 if (high_util or low_slack) else 0


def compute_state(stagnation_steps, old_routes, new_routes, dataset=None, report=None):
    # 27 states = 3 (stagnation) x 3 (compactness) x 3 (feasibility pressure)
    s_bin = stagnation_bin(stagnation_steps)
    if dataset is None:
        c_bin = 0
        p_bin = 0
    else:
        c_bin = consolidation_bin(new_routes, dataset)
        p_bin = pressure_bin(new_routes, dataset, report=report)
    return (s_bin * 3 + c_bin) * 3 + p_bin


def state_components(state):
    s_bin = int(state) // 9
    rem = int(state) % 9
    c_bin = rem // 3
    p_bin = rem % 3
    return s_bin, c_bin, p_bin


TRAINVAL_STATE_COUNT = 4 * 3 * 3 * 3 * 3


def trainval_stagnation_bin(stagnation_steps):
    b1, b2 = config.ALNS_Q_CONFIG.get("stagnation_bins", (400, 2500))
    if stagnation_steps <= b1:
        return 0
    if stagnation_steps <= b2:
        return 1
    if stagnation_steps <= 2 * b2:
        return 2
    return 3


def trainval_compaction_bin(routes, dataset):
    stats = _route_stats(routes, dataset)
    fleet_count = len(getattr(dataset, "fleets", [])) if dataset is not None else stats["used_vessels"]
    weak_route = stats["min_load_ratio"] <= 0.68 or stats["avg_load_ratio"] <= 0.76
    if weak_route:
        return 0
    if fleet_count > 0 and stats["used_vessels"] < fleet_count:
        # Already compacted and no obvious weak route remains.
        return 2
    return 1


def trainval_pressure_bin(routes, dataset):
    stats = _route_stats(routes, dataset)
    if stats["max_load_ratio"] >= 0.97 or stats["avg_slack"] <= 0.50:
        return 2
    if stats["max_load_ratio"] >= 0.90 or stats["avg_slack"] <= 1.25:
        return 1
    return 0


def trainval_feasibility_bin(routes, dataset, report=None):
    if dataset is None:
        return 0
    report = report if report is not None else route_constraint_report(routes, dataset)
    over_ratio, total_tw = _pressure_metrics(report)
    if over_ratio <= 1e-9 and total_tw <= 1e-9:
        return 0
    if (
        over_ratio <= float(config.ALNS_Q_CONFIG.get("strategic_infeasible_overload_ratio", 0.05))
        and total_tw <= float(config.ALNS_Q_CONFIG.get("strategic_infeasible_tw_hours", 2.0))
    ):
        return 1
    return 2


def trainval_topology_bin(old_routes, new_routes):
    div = edge_diversity(old_routes, new_routes)
    if div < 0.08:
        return 0
    if div < 0.28:
        return 1
    return 2


def compute_trainval_state(stagnation_steps, old_routes, new_routes, dataset=None, report=None):
    """Richer train/validation/test state for offline-trained tabular RL.

    Keep online RL compact at 27 states, but give train-val-test enough context
    to learn route compaction, repair pressure, and topology movement. The size
    is intentionally bounded (324 states) to avoid an unlearnable Q-table.
    """
    s = trainval_stagnation_bin(stagnation_steps)
    if dataset is None:
        c = p = f = 0
    else:
        c = trainval_compaction_bin(new_routes, dataset)
        p = trainval_pressure_bin(new_routes, dataset)
        f = trainval_feasibility_bin(new_routes, dataset, report=report)
    t = trainval_topology_bin(old_routes, new_routes)
    return (((s * 3 + c) * 3 + p) * 3 + f) * 3 + t


def trainval_state_components(state):
    value = int(state)
    t = value % 3
    value //= 3
    f = value % 3
    value //= 3
    p = value % 3
    value //= 3
    c = value % 3
    s = value // 3
    return s, c, p, f, t


def choose_destroy_q(n_debris):
    q_min = max(2, int(round(config.DESTROY_Q_MIN_RATIO * n_debris)), getattr(config, "DESTROY_Q_MIN_ABS", 5))
    q_max = max(q_min, int(round(config.DESTROY_Q_MAX_RATIO * n_debris)))
    q_max = min(q_max, getattr(config, "DESTROY_Q_MAX_ABS", 9), n_debris)
    q_max = max(q_min, q_max)
    return random.randint(q_min, q_max)


def curated_actions():
    # Curated structural actions shared by RL, Adaptive, and random ALNS.
    # The pool is intentionally compact but not forced to 20 actions.
    return [
        ("load_balanced+regret2", load_balanced_removal, regret_insert),
        ("load_balanced+temporal_corridor", load_balanced_removal, temporal_corridor_regret),
        ("route+regret2", weak_route_removal, regret_insert),
        ("bad_edge+temporal_corridor", bad_edge_removal, temporal_corridor_regret),
        ("route+elimination_chain", weak_route_removal, route_elimination_chain_insert),
        ("shaw+regret2", shaw_removal, regret_insert),
        ("shaw+temporal_corridor", shaw_removal, temporal_corridor_regret),
        ("neighbor_graph+regret2", neighbor_graph_removal, regret_insert),
        ("neighbor_graph+struct_regret3", neighbor_graph_removal, structural_regret3_insert),
        ("bad_edge+regret2", bad_edge_removal, regret_insert),
        ("bad_edge+struct_regret3", bad_edge_removal, structural_regret3_insert),
        ("tw_conflict+regret2", time_window_conflict_removal, regret_insert),
        ("tw_conflict+temporal_corridor", time_window_conflict_removal, temporal_corridor_regret),
        ("boundary+regret2", boundary_removal, regret_insert),
        ("boundary+temporal_corridor", boundary_removal, temporal_corridor_regret),
        ("random+regret2", random_removal, regret_insert),
        ("random+temporal_corridor", random_removal, temporal_corridor_regret),
        ("load_balanced+fuel_regret", load_balanced_removal, fuel_regret_insert),
        ("feas_repair+regret2", feasibility_repair_removal, regret_insert),
        ("feas_repair+temporal_corridor", feasibility_repair_removal, temporal_corridor_regret),
        ("feas_repair+struct_regret3", feasibility_repair_removal, structural_regret3_insert),
    ]


def neighbor_action_ids(actions):
    return [idx for idx, (_, destroy_op, _) in enumerate(actions) if destroy_op.__name__ == "neighbor_graph_removal"]


def scheduled_neighbor_enabled(iteration, total_iterations):
    ratio = float(getattr(config, "RL_NEIGHBOR_ENABLE_RATIO", 0.30))
    threshold = int(max(1, total_iterations) * max(0.0, min(1.0, ratio)))
    return iteration >= threshold
