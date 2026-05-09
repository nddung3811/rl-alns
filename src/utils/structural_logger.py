"""
Structural Metrics Logger for Action Semantics Validation.

Measures topology-change behavior of destroy/repair action pairs:
- Edge overlap (topology preservation)
- Route overlap (route partition stability)
- Waiting/slack redistribution (temporal restructuring)
- Per-action acceptance statistics
- Breakthrough metrics
"""

import math
import statistics


# ─────────────────────────────────────────────────────
# EDGE SET EXTRACTION
# ─────────────────────────────────────────────────────

def _extract_edge_set(solution):
    """
    Extract the full edge set from a solution.

    Edges include:
        depot -> first node
        internal edges
        last node -> depot

    Returns set of (src, dst) tuples where depot is represented as "depot".
    """
    edges = set()
    for route in solution.routes:
        if not route:
            continue
        edges.add(("depot", route[0]))
        for i in range(len(route) - 1):
            edges.add((route[i], route[i + 1]))
        edges.add((route[-1], "depot"))
    return edges


# ─────────────────────────────────────────────────────
# ROUTE MEMBERSHIP EXTRACTION
# ─────────────────────────────────────────────────────

def _extract_route_map(solution):
    """
    Map each customer to its route index.
    Returns dict {node: route_idx}.
    """
    route_map = {}
    for route_idx, route in enumerate(solution.routes):
        for node in route:
            route_map[node] = route_idx
    return route_map


# ─────────────────────────────────────────────────────
# TEMPORAL METRICS
# ─────────────────────────────────────────────────────

def _compute_temporal_metrics(solution, dataset):
    """
    Compute per-route and global temporal metrics.

    Returns dict with:
        total_waiting, total_slack, min_slack, slack_values (list),
        waiting_per_route (list), slack_per_route (list)
    """
    total_waiting = 0.0
    total_slack = 0.0
    min_slack = math.inf
    slack_values = []
    waiting_per_route = []
    slack_per_route = []

    for route_idx, route in enumerate(solution.routes):
        if not route:
            waiting_per_route.append(0.0)
            slack_per_route.append(0.0)
            continue

        fleet = dataset.fleets[
            min(route_idx, len(dataset.fleets) - 1)
        ]
        speed = max(fleet["speed_kmh"], 1e-9)

        time = 0.0
        prev = "depot"
        route_waiting = 0.0
        route_slack = 0.0

        for node in route:
            if prev == "depot":
                dist = dataset.dist_depot_to_point(node)
            else:
                dist = dataset.dist_point_to_point(prev, node)

            arrival = time + dist / speed
            tw_start = dataset.tw_start[node]
            tw_end = dataset.tw_end[node]

            wait = max(0.0, tw_start - arrival)
            effective_arrival = max(arrival, tw_start)
            slack = max(0.0, tw_end - effective_arrival)

            route_waiting += wait
            route_slack += slack
            min_slack = min(min_slack, slack)
            slack_values.append(slack)

            time = effective_arrival + dataset.service_times[node]
            prev = node

        total_waiting += route_waiting
        total_slack += route_slack
        waiting_per_route.append(route_waiting)
        slack_per_route.append(route_slack)

    if min_slack is math.inf:
        min_slack = 0.0

    return {
        "total_waiting": total_waiting,
        "total_slack": total_slack,
        "min_slack": min_slack,
        "avg_slack": (
            statistics.mean(slack_values) if slack_values else 0.0
        ),
        "slack_variance": (
            statistics.variance(slack_values) if len(slack_values) > 1 else 0.0
        ),
        "waiting_per_route": waiting_per_route,
        "slack_per_route": slack_per_route,
    }


# ─────────────────────────────────────────────────────
# ORIGINAL ROUTE MAP (for anti-snapback repairs)
# ─────────────────────────────────────────────────────

def build_original_route_map(solution):
    """
    Build original_route_map with prev/next context for anti_snapback_repair
    and cross_route_temporal_repair.

    Returns dict:
        {node: {"route": route_idx, "prev": prev_node_or_None, "next": next_node_or_None}}
    """
    original_map = {}
    for route_idx, route in enumerate(solution.routes):
        for idx, node in enumerate(route):
            prev_node = route[idx - 1] if idx > 0 else None
            next_node = route[idx + 1] if idx < len(route) - 1 else None
            original_map[node] = {
                "route": route_idx,
                "prev": prev_node,
                "next": next_node,
            }
    return original_map


# ─────────────────────────────────────────────────────
# STRUCTURAL METRICS COMPUTATION
# ─────────────────────────────────────────────────────

def compute_structural_metrics(
    solution_before,
    solution_after,
    dataset,
):
    """
    Compute structural change metrics between two solutions.

    Parameters
    ----------
    solution_before : Solution
        State before action.
    solution_after : Solution
        State after action.
    dataset : MarineDataset
        Problem instance.

    Returns
    -------
    dict with keys:
        edge_overlap, route_overlap,
        delta_total_waiting, delta_total_slack,
        delta_avg_slack, delta_min_slack, delta_slack_variance,
        delta_waiting_std,
        cost_before, cost_after, delta_cost
    """

    # --- Edge Overlap ---
    edges_before = _extract_edge_set(solution_before)
    edges_after = _extract_edge_set(solution_after)

    if edges_before:
        shared_edges = edges_before & edges_after
        edge_overlap = len(shared_edges) / len(edges_before)
    else:
        edge_overlap = 1.0

    # --- Route Overlap ---
    route_map_before = _extract_route_map(solution_before)
    route_map_after = _extract_route_map(solution_after)

    all_customers = set(route_map_before.keys()) | set(route_map_after.keys())
    if all_customers:
        same_route_count = sum(
            1 for node in all_customers
            if route_map_before.get(node) == route_map_after.get(node)
        )
        route_overlap = same_route_count / len(all_customers)
    else:
        route_overlap = 1.0

    # --- Temporal Metrics ---
    temporal_before = _compute_temporal_metrics(solution_before, dataset)
    temporal_after = _compute_temporal_metrics(solution_after, dataset)

    delta_total_waiting = (
        temporal_after["total_waiting"] - temporal_before["total_waiting"]
    )
    delta_total_slack = (
        temporal_after["total_slack"] - temporal_before["total_slack"]
    )
    delta_avg_slack = (
        temporal_after["avg_slack"] - temporal_before["avg_slack"]
    )
    delta_min_slack = (
        temporal_after["min_slack"] - temporal_before["min_slack"]
    )
    delta_slack_variance = (
        temporal_after["slack_variance"] - temporal_before["slack_variance"]
    )

    # Waiting redistribution: change in std of per-route waiting
    std_before = (
        statistics.stdev(temporal_before["waiting_per_route"])
        if len(temporal_before["waiting_per_route"]) > 1
        else 0.0
    )
    std_after = (
        statistics.stdev(temporal_after["waiting_per_route"])
        if len(temporal_after["waiting_per_route"]) > 1
        else 0.0
    )
    delta_waiting_std = std_after - std_before

    # --- Cost ---
    cost_before = (
        solution_before.cost
        if solution_before.cost is not None
        else math.inf
    )
    cost_after = (
        solution_after.cost
        if solution_after.cost is not None
        else math.inf
    )
    delta_cost = cost_after - cost_before

    return {
        "edge_overlap": edge_overlap,
        "route_overlap": route_overlap,
        "delta_total_waiting": delta_total_waiting,
        "delta_total_slack": delta_total_slack,
        "delta_avg_slack": delta_avg_slack,
        "delta_min_slack": delta_min_slack,
        "delta_slack_variance": delta_slack_variance,
        "delta_waiting_std": delta_waiting_std,
        "cost_before": cost_before,
        "cost_after": cost_after,
        "delta_cost": delta_cost,
    }


# ─────────────────────────────────────────────────────
# PER-ACTION STATISTICS TRACKER
# ─────────────────────────────────────────────────────

class ActionStatsTracker:
    """
    Tracks per-action statistics over iterations.

    Usage:
        tracker = ActionStatsTracker()
        tracker.record(action_name, metrics_dict, accepted, feasible, improved_best)
        summary = tracker.summary()
    """

    def __init__(self):
        self._stats = {}

    def _ensure_action(self, action_name):
        if action_name not in self._stats:
            self._stats[action_name] = {
                "attempts": 0,
                "accepted": 0,
                "feasible_accepted": 0,
                "rejected": 0,
                "best_improvements": 0,
                "edge_overlaps": [],
                "route_overlaps": [],
                "delta_costs": [],
                "delta_total_waitings": [],
                "delta_total_slacks": [],
                "delta_avg_slacks": [],
                "delta_min_slacks": [],
                "delta_slack_variances": [],
                "delta_waiting_stds": [],
                "best_improvement_magnitudes": [],
            }

    def record(
        self,
        action_name,
        metrics,
        accepted,
        feasible,
        improved_best,
        best_improvement_magnitude=0.0,
    ):
        """Record one iteration's metrics for an action."""

        self._ensure_action(action_name)
        s = self._stats[action_name]

        s["attempts"] += 1

        if accepted:
            s["accepted"] += 1
            if feasible:
                s["feasible_accepted"] += 1
        else:
            s["rejected"] += 1

        if improved_best:
            s["best_improvements"] += 1
            s["best_improvement_magnitudes"].append(
                best_improvement_magnitude
            )

        s["edge_overlaps"].append(metrics["edge_overlap"])
        s["route_overlaps"].append(metrics["route_overlap"])
        s["delta_costs"].append(metrics["delta_cost"])
        s["delta_total_waitings"].append(metrics["delta_total_waiting"])
        s["delta_total_slacks"].append(metrics["delta_total_slack"])
        s["delta_avg_slacks"].append(metrics["delta_avg_slack"])
        s["delta_min_slacks"].append(metrics["delta_min_slack"])
        s["delta_slack_variances"].append(metrics["delta_slack_variance"])
        s["delta_waiting_stds"].append(metrics["delta_waiting_std"])

    def summary(self):
        """
        Return per-action summary as dict of dicts.

        Each action maps to a dict with aggregated statistics.
        """
        result = {}

        for action_name, s in self._stats.items():
            attempts = max(s["attempts"], 1)

            def _safe_mean(lst):
                return statistics.mean(lst) if lst else 0.0

            def _safe_std(lst):
                return statistics.stdev(lst) if len(lst) > 1 else 0.0

            result[action_name] = {
                "attempts": s["attempts"],
                "accepted": s["accepted"],
                "feasible_accepted": s["feasible_accepted"],
                "rejected": s["rejected"],
                "accepted_rate": s["accepted"] / attempts,
                "feasible_rate": s["feasible_accepted"] / attempts,
                "best_improvements": s["best_improvements"],
                "best_improve_rate": s["best_improvements"] / attempts,
                # Edge overlap
                "mean_edge_overlap": _safe_mean(s["edge_overlaps"]),
                "std_edge_overlap": _safe_std(s["edge_overlaps"]),
                # Route overlap
                "mean_route_overlap": _safe_mean(s["route_overlaps"]),
                "std_route_overlap": _safe_std(s["route_overlaps"]),
                # Cost
                "mean_delta_cost": _safe_mean(s["delta_costs"]),
                "std_delta_cost": _safe_std(s["delta_costs"]),
                # Temporal
                "mean_delta_waiting": _safe_mean(s["delta_total_waitings"]),
                "mean_delta_slack": _safe_mean(s["delta_total_slacks"]),
                "mean_delta_avg_slack": _safe_mean(s["delta_avg_slacks"]),
                "mean_delta_min_slack": _safe_mean(s["delta_min_slacks"]),
                "mean_delta_slack_var": _safe_mean(s["delta_slack_variances"]),
                "mean_delta_waiting_std": _safe_mean(s["delta_waiting_stds"]),
                # Breakthrough
                "mean_breakthrough": _safe_mean(
                    s["best_improvement_magnitudes"]
                ),
                "max_breakthrough": (
                    max(s["best_improvement_magnitudes"])
                    if s["best_improvement_magnitudes"]
                    else 0.0
                ),
            }

        return result

    def per_iteration_rows(self):
        """
        Return list of dicts (one per recorded iteration) for CSV export.
        """
        rows = []
        # Track iteration index per action
        counters = {a: 0 for a in self._stats}

        # Interleave by rebuilding from stored lists
        for action_name, s in self._stats.items():
            for i in range(s["attempts"]):
                row = {
                    "action": action_name,
                    "iteration": i,
                    "edge_overlap": s["edge_overlaps"][i],
                    "route_overlap": s["route_overlaps"][i],
                    "delta_cost": s["delta_costs"][i],
                    "delta_total_waiting": s["delta_total_waitings"][i],
                    "delta_total_slack": s["delta_total_slacks"][i],
                    "delta_avg_slack": s["delta_avg_slacks"][i],
                    "delta_min_slack": s["delta_min_slacks"][i],
                    "delta_slack_variance": s["delta_slack_variances"][i],
                    "delta_waiting_std": s["delta_waiting_stds"][i],
                }
                rows.append(row)

        return rows
