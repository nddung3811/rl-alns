from __future__ import annotations

import random

import config

from src.operators.destroy import (
    bad_edge_removal,
    boundary_removal,
    load_balanced_removal,
    neighbor_graph_removal,
    random_removal,
    route_removal,
    shaw_removal,
    time_window_conflict_removal,
)
from src.operators.repair import (
    fuel_regret_insert,
    regret_insert,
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


def edge_diversity(old_routes, new_routes):
    old_e = route_edges(old_routes)
    new_e = route_edges(new_routes)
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
        "avg_slack": avg_slack,
    }


def consolidation_bin(routes, dataset):
    stats = _route_stats(routes, dataset)
    if stats["used_vessels"] < 2:
        return 0
    tiny_route = any(len(route) <= 5 for route in routes if route)
    # 1 = co kha nang dong bot tau (route rat nho hoac load ratio thap)
    return 1 if (tiny_route or stats["min_load_ratio"] <= 0.65) else 0


def pressure_bin(routes, dataset):
    stats = _route_stats(routes, dataset)
    high_util = stats["max_load_ratio"] >= 0.95
    low_slack = stats["avg_slack"] <= 0.75
    return 1 if (high_util or low_slack) else 0


def compute_state(stagnation_steps, old_routes, new_routes, dataset=None):
    # 12 states = 3 (stagnation) x 2 (consolidation) x 2 (pressure)
    s_bin = stagnation_bin(stagnation_steps)
    if dataset is None:
        c_bin = 0
        p_bin = 0
    else:
        c_bin = consolidation_bin(new_routes, dataset)
        p_bin = pressure_bin(new_routes, dataset)
    return (s_bin * 2 + c_bin) * 2 + p_bin


def state_components(state):
    s_bin = int(state) // 4
    rem = int(state) % 4
    c_bin = rem // 2
    p_bin = rem % 2
    return s_bin, c_bin, p_bin


def choose_destroy_q(n_debris):
    q_min = max(2, int(round(config.DESTROY_Q_MIN_RATIO * n_debris)), getattr(config, "DESTROY_Q_MIN_ABS", 5))
    q_max = max(q_min, int(round(config.DESTROY_Q_MAX_RATIO * n_debris)))
    q_max = min(q_max, getattr(config, "DESTROY_Q_MAX_ABS", 9), n_debris)
    q_max = max(q_min, q_max)
    return random.randint(q_min, q_max)


def curated_actions():
    # Curated 20 actions: khai thac la chinh, nhung van co slot de thoat ket.
    return [
        ("load_balanced+regret2", load_balanced_removal, regret_insert),
        ("load_balanced+temporal_corridor", load_balanced_removal, temporal_corridor_regret),
        ("load_balanced+struct_regret3", load_balanced_removal, structural_regret3_insert),
        ("route+regret2", route_removal, regret_insert),
        ("route+temporal_corridor", route_removal, temporal_corridor_regret),
        ("route+struct_regret3", route_removal, structural_regret3_insert),
        ("shaw+regret2", shaw_removal, regret_insert),
        ("shaw+struct_regret3", shaw_removal, structural_regret3_insert),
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
        ("route+fuel_regret", route_removal, fuel_regret_insert),
    ]


def neighbor_action_ids(actions):
    return [idx for idx, (_, destroy_op, _) in enumerate(actions) if destroy_op.__name__ == "neighbor_graph_removal"]


def scheduled_neighbor_enabled(iteration, total_iterations):
    ratio = float(getattr(config, "RL_NEIGHBOR_ENABLE_RATIO", 0.30))
    threshold = int(max(1, total_iterations) * max(0.0, min(1.0, ratio)))
    return iteration >= threshold
