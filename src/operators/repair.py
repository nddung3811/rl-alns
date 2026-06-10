import math
import random
import config
from .scales import get_operator_scales
from src.utils.fitness import marine_route_fitness, route_constraint_report, solution_is_feasible


def _refresh_solution_cost(solution, dataset, evaluate):
    evaluate(solution, dataset)
    return solution.cost


def _route_cost_cache(solution, dataset):
    return [
        marine_route_fitness(route, route_idx, dataset)
        for route_idx, route in enumerate(solution.routes)
    ]


def _insertion_cost_from_cache(solution, dataset, node, route_idx, pos, route_costs):
    if route_idx >= len(solution.routes):
        return math.inf
    old_route = solution.routes[route_idx]
    new_route = old_route[:pos] + [node] + old_route[pos:]
    new_route_cost = marine_route_fitness(new_route, route_idx, dataset)
    return solution.cost - route_costs[route_idx] + new_route_cost


def _commit_insert_with_cache(solution, dataset, node, route_idx, pos, route_costs):
    old_route_cost = route_costs[route_idx]
    solution.routes[route_idx].insert(pos, node)
    new_route_cost = marine_route_fitness(solution.routes[route_idx], route_idx, dataset)
    solution.cost = solution.cost - old_route_cost + new_route_cost
    route_costs[route_idx] = new_route_cost


def insertion_cost(solution, dataset, evaluate, node, route_idx, pos):
    if route_idx >= len(solution.routes):
        return math.inf

    base_cost = solution.cost
    if base_cost is None or not math.isfinite(base_cost):
        base_cost = _refresh_solution_cost(solution, dataset, evaluate)

    old_route = solution.routes[route_idx]
    new_route = old_route[:pos] + [node] + old_route[pos:]
    old_route_cost = marine_route_fitness(old_route, route_idx, dataset)
    new_route_cost = marine_route_fitness(new_route, route_idx, dataset)
    return base_cost - old_route_cost + new_route_cost


def _route_risk(route, route_idx, dataset):
    if route_idx >= len(dataset.fleets):
        return 1e9, 1e9

    fleet = dataset.fleets[route_idx]
    speed = max(fleet["speed_kmh"], 1e-9)
    capacity = fleet["capacity_tons"]

    time = float(getattr(config, "WORK_START_TIME", 8.0))
    load = 0.0
    prev = "depot"
    min_slack = math.inf

    for node in route:
        if prev == "depot":
            dist = dataset.dist_depot_to_point(node)
        else:
            dist = dataset.dist_point_to_point(prev, node)

        arrival = time + dist / speed
        tw_start = dataset.tw_start[node]
        tw_end = dataset.tw_end[node]
        effective_arrival = max(arrival, tw_start)
        min_slack = min(min_slack, tw_end - effective_arrival)

        time = effective_arrival + dataset.service_times[node]
        load += dataset.weights[node]
        prev = node

    slack_risk = 0.0 if min_slack is math.inf else max(0.0, 1.5 - min_slack)
    load_risk = max(0.0, (load / capacity) - 0.88) if capacity > 0 else 1e9
    return slack_risk, load_risk


def smart_insertion_cost(solution, dataset, evaluate, node, route_idx, pos):
    if route_idx >= len(solution.routes):
        return math.inf, math.inf

    raw_cost = insertion_cost(solution, dataset, evaluate, node, route_idx, pos)
    candidate_route = solution.routes[route_idx][:pos] + [node] + solution.routes[route_idx][pos:]

    slack_risk, load_risk = _route_risk(
        candidate_route,
        route_idx,
        dataset
    )

    score = raw_cost + 300.0 * slack_risk + 150.0 * load_risk
    return score, raw_cost


def best_insertion_position(solution, dataset, evaluate, node):
    best_cost = math.inf
    best_route = None
    best_pos = None

    for route_idx, route in enumerate(solution.routes):
        for pos in range(len(route) + 1):
            cost = insertion_cost(
                solution,
                dataset,
                evaluate,
                node,
                route_idx,
                pos
            )

            if cost < best_cost:
                best_cost = cost
                best_route = route_idx
                best_pos = pos

    return best_route, best_pos, best_cost


def greedy_insert(solution, dataset, evaluate, removed, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    for node in removed:
        route_idx, pos, _ = best_insertion_position(
            solution,
            dataset,
            evaluate,
            node
        )

        if route_idx is None:
            continue
        solution.routes[route_idx].insert(pos, node)
        _refresh_solution_cost(solution, dataset, evaluate)

    return solution


def regret_insert(solution, dataset, evaluate, removed, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    route_costs = _route_cost_cache(solution, dataset)
    removed = removed[:]
    forbid_empty_route_insert = bool(kwargs.get("forbid_empty_route_insert", False))

    while removed:
        best_node = None
        best_route = None
        best_pos = None
        best_regret = -math.inf

        for node in removed:
            costs = []
            locations = []
            has_non_empty_route = any(len(r) > 0 for r in solution.routes)

            for route_idx, route in enumerate(solution.routes):
                if forbid_empty_route_insert and has_non_empty_route and len(route) == 0:
                    continue
                for pos in range(len(route) + 1):
                    cost = _insertion_cost_from_cache(
                        solution,
                        dataset,
                        node,
                        route_idx,
                        pos,
                        route_costs
                    )
                    costs.append(cost)
                    locations.append((route_idx, pos))

            if (not costs) and forbid_empty_route_insert:
                for route_idx, route in enumerate(solution.routes):
                    for pos in range(len(route) + 1):
                        cost = _insertion_cost_from_cache(
                            solution,
                            dataset,
                            node,
                            route_idx,
                            pos,
                            route_costs
                        )
                        costs.append(cost)
                        locations.append((route_idx, pos))

            if not costs:
                continue

            costs_sorted = sorted(costs)
            c1 = costs_sorted[0]
            c2 = costs_sorted[1] if len(costs_sorted) > 1 else c1 + 1000.0
            regret = c2 - c1

            if regret > best_regret:
                best_regret = regret
                idx = costs.index(c1)
                best_node = node
                best_route, best_pos = locations[idx]

        if best_node is None or best_route is None:
            break

        _commit_insert_with_cache(solution, dataset, best_node, best_route, best_pos, route_costs)

        removed.remove(best_node)

    return solution


def noise_insert(solution, dataset, evaluate, removed, noise_level=0.05, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    for node in removed:
        best_score = math.inf
        best_route = None
        best_pos = None

        for route_idx, route in enumerate(solution.routes):
            for pos in range(len(route) + 1):
                cost = insertion_cost(
                    solution,
                    dataset,
                    evaluate,
                    node,
                    route_idx,
                    pos
                )

                noise = random.uniform(0, noise_level * max(cost, 1.0))
                score = cost + noise

                if score < best_score:
                    best_score = score
                    best_route = route_idx
                    best_pos = pos

        if best_route is None:
            continue
        solution.routes[best_route].insert(best_pos, node)
        _refresh_solution_cost(solution, dataset, evaluate)

    return solution


def regret3_insert(solution, dataset, evaluate, removed, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    removed = removed[:]

    while removed:
        best_node = None
        best_route = None
        best_pos = None
        best_regret = -math.inf

        for node in removed:
            costs = []
            locations = []

            for route_idx, route in enumerate(solution.routes):
                for pos in range(len(route) + 1):
                    cost = insertion_cost(
                        solution,
                        dataset,
                        evaluate,
                        node,
                        route_idx,
                        pos
                    )
                    costs.append(cost)
                    locations.append((route_idx, pos))

            costs_sorted = sorted(costs)
            c1 = costs_sorted[0]
            c3 = costs_sorted[2] if len(costs_sorted) > 2 else costs_sorted[-1]
            regret = c3 - c1

            if regret > best_regret:
                best_regret = regret
                idx = costs.index(c1)
                best_node = node
                best_route, best_pos = locations[idx]

        if best_node is None or best_route is None:
            break

        solution.routes[best_route].insert(best_pos, best_node)
        _refresh_solution_cost(solution, dataset, evaluate)

        removed.remove(best_node)

    return solution


def smart_regret_insert(solution, dataset, evaluate, removed, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    removed = list(removed)

    while removed:
        chosen_node = None
        chosen_route = None
        chosen_pos = None
        best_regret = -math.inf
        best_primary_cost = math.inf

        for node in removed:
            scored_moves = []

            for route_idx, route in enumerate(solution.routes):
                for pos in range(len(route) + 1):
                    score, raw_cost = smart_insertion_cost(
                        solution,
                        dataset,
                        evaluate,
                        node,
                        route_idx,
                        pos
                    )
                    scored_moves.append((score, raw_cost, route_idx, pos))

            scored_moves.sort(key=lambda x: x[0])
            primary = scored_moves[0][0]
            secondary = scored_moves[1][0] if len(scored_moves) > 1 else primary + 1000.0
            regret = secondary - primary

            if regret > best_regret or (
                math.isclose(regret, best_regret) and scored_moves[0][1] < best_primary_cost
            ):
                best_regret = regret
                best_primary_cost = scored_moves[0][1]
                chosen_node = node
                _, _, chosen_route, chosen_pos = scored_moves[0]

        if chosen_node is None or chosen_route is None:
            break

        solution.routes[chosen_route].insert(chosen_pos, chosen_node)
        _refresh_solution_cost(solution, dataset, evaluate)

        removed.remove(chosen_node)

    return solution


def pair_insert(solution, dataset, evaluate, removed, **kwargs):
    if not removed:
        return solution

    _refresh_solution_cost(solution, dataset, evaluate)
    removed = list(removed)

    while removed:
        if len(removed) == 1:
            node = removed.pop()
            route_idx, pos, _ = best_insertion_position(
                solution,
                dataset,
                evaluate,
                node
            )

            if route_idx is not None:
                solution.routes[route_idx].insert(pos, node)
                _refresh_solution_cost(solution, dataset, evaluate)

            continue

        best_pair = None
        best_route = None
        best_pos = None
        best_cost = math.inf

        for i in range(len(removed)):
            for j in range(i + 1, len(removed)):
                n1 = removed[i]
                n2 = removed[j]

                for route_idx, route in enumerate(solution.routes):
                    for pos in range(len(route) + 1):
                        route = solution.routes[route_idx]
                        candidate_route = route[:pos] + [n1, n2] + route[pos:]
                        old_route_cost = marine_route_fitness(route, route_idx, dataset)
                        new_route_cost = marine_route_fitness(candidate_route, route_idx, dataset)
                        temp_cost = solution.cost - old_route_cost + new_route_cost

                        if temp_cost < best_cost:
                            best_cost = temp_cost
                            best_pair = (n1, n2)
                            best_route = route_idx
                            best_pos = pos

        if best_pair is None:
            node = removed.pop()
            route_idx, pos, _ = best_insertion_position(
                solution,
                dataset,
                evaluate,
                node
            )

            if route_idx is not None:
                solution.routes[route_idx].insert(pos, node)
                _refresh_solution_cost(solution, dataset, evaluate)

            continue

        n1, n2 = best_pair

        solution.routes[best_route].insert(best_pos, n1)
        solution.routes[best_route].insert(best_pos + 1, n2)
        _refresh_solution_cost(solution, dataset, evaluate)

        removed.remove(n1)
        removed.remove(n2)

    return solution

def temporal_corridor_regret(
    partial_solution,
    dataset,
    evaluate_solution,
    removed_nodes,
    alpha=30.0,
    beta=20.0,
    **kwargs
):
    """
    Repair with temporal corridor awareness.
    Score = insertion_cost + alpha * temporal_mismatch - beta * corridor_density
    """
    _refresh_solution_cost(partial_solution, dataset, evaluate_solution)
    route_costs = _route_cost_cache(partial_solution, dataset)
    removed = list(removed_nodes)
    forbid_empty_route_insert = bool(kwargs.get("forbid_empty_route_insert", False))
    
    while removed:
        best_node = None
        best_route_idx = None
        best_pos = None
        best_regret = -float("inf")
        
        for node in removed:
            scores = []
            locs = []
            
            node_center = (dataset.tw_start[node] + dataset.tw_end[node]) / 2
            has_non_empty_route = any(len(r) > 0 for r in partial_solution.routes)
            
            for ri, route in enumerate(partial_solution.routes):
                if forbid_empty_route_insert and has_non_empty_route and len(route) == 0:
                    continue
                # Calculate route temporal center
                if not route:
                    route_center = node_center # default to node center if empty
                else:
                    centers = [(dataset.tw_start[n] + dataset.tw_end[n]) / 2 for n in route]
                    route_center = sum(centers) / len(centers)
                
                temporal_mismatch = abs(node_center - route_center)
                corridor_density = len(route)
                
                for pos in range(len(route) + 1):
                    candidate_cost = _insertion_cost_from_cache(
                        partial_solution,
                        dataset,
                        node,
                        ri,
                        pos,
                        route_costs,
                    )
                    base_cost = candidate_cost - partial_solution.cost
                    
                    # Score calculation
                    score = base_cost + alpha * temporal_mismatch - beta * corridor_density
                    scores.append(score)
                    locs.append((ri, pos))

            if (not scores) and forbid_empty_route_insert:
                for ri, route in enumerate(partial_solution.routes):
                    if not route:
                        route_center = node_center
                    else:
                        centers = [(dataset.tw_start[n] + dataset.tw_end[n]) / 2 for n in route]
                        route_center = sum(centers) / len(centers)
                    temporal_mismatch = abs(node_center - route_center)
                    corridor_density = len(route)
                    for pos in range(len(route) + 1):
                        candidate_cost = _insertion_cost_from_cache(
                            partial_solution,
                            dataset,
                            node,
                            ri,
                            pos,
                            route_costs,
                        )
                        base_cost = candidate_cost - partial_solution.cost
                        score = base_cost + alpha * temporal_mismatch - beta * corridor_density
                        scores.append(score)
                        locs.append((ri, pos))
            
            if not scores:
                continue
                
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i])
            s1 = scores[sorted_indices[0]]
            s2 = scores[sorted_indices[1]] if len(scores) > 1 else s1 + 1000.0
            regret = s2 - s1
            
            if regret > best_regret:
                best_regret = regret
                best_node = node
                best_route_idx, best_pos = locs[sorted_indices[0]]
                
        if best_node is not None:
            _commit_insert_with_cache(
                partial_solution,
                dataset,
                best_node,
                best_route_idx,
                best_pos,
                route_costs,
            )
            removed.remove(best_node)
        else:
            break
            
    return partial_solution

def structural_regret3_insert(
    solution,
    dataset,
    evaluate,
    removed,
    original_routes=None,
    old_edges=None,
    old_cost=None,
    same_route_penalty_ratio=0.018,
    edge_rebuild_penalty_ratio=0.008,
    temporal_penalty_ratio=0.004,
    **kwargs
):
    """
    Structural Regret-3 Repair

    Goals:
    - Avoid route snapback
    - Avoid edge reconstruction
    - Encourage temporal regrouping
    - Keep feasibility stable
    - Maintain controlled diversification
    """

    removed = list(removed)
    _refresh_solution_cost(solution, dataset, evaluate)
    route_costs = _route_cost_cache(solution, dataset)
    forbid_empty_route_insert = bool(kwargs.get("forbid_empty_route_insert", False))

    if original_routes is None:
        original_routes = {}

    if old_edges is None:
        old_edges = set()

    old_edge_pairs = {(e[1], e[2]) for e in old_edges}

    if old_cost is not None and math.isfinite(old_cost):
        base_scale = max(old_cost, 1.0)
    else:
        base_scale = max(solution.cost or 1.0, 1.0)
    scales = get_operator_scales(dataset, old_cost=base_scale)
    same_route_penalty = scales["same_route_penalty"] if same_route_penalty_ratio == 0.018 else same_route_penalty_ratio * base_scale
    edge_rebuild_penalty = scales["edge_rebuild_penalty"] if edge_rebuild_penalty_ratio == 0.008 else edge_rebuild_penalty_ratio * base_scale
    temporal_penalty_weight = scales["temporal_penalty_weight"] if temporal_penalty_ratio == 0.004 else temporal_penalty_ratio * base_scale

    while removed:

        chosen_node = None
        chosen_route = None
        chosen_pos = None

        best_regret = -math.inf
        best_primary_cost = math.inf

        for node in removed:

            candidate_moves = []

            node_tw_center = (
                dataset.tw_start[node]
                + dataset.tw_end[node]
            ) / 2.0
            has_non_empty_route = any(len(r) > 0 for r in solution.routes)

            for route_idx, route in enumerate(solution.routes):
                if forbid_empty_route_insert and has_non_empty_route and len(route) == 0:
                    continue

                # -----------------------------------
                # Route temporal center
                # -----------------------------------
                if route:
                    route_center = sum(
                        (
                            dataset.tw_start[n]
                            + dataset.tw_end[n]
                        ) / 2.0
                        for n in route
                    ) / len(route)
                else:
                    route_center = node_tw_center

                temporal_penalty = abs(
                    node_tw_center - route_center
                )

                for pos in range(len(route) + 1):
                    candidate_route = route[:pos] + [node] + route[pos:]
                    candidate_cost = (
                        solution.cost
                        - route_costs[route_idx]
                        + marine_route_fitness(candidate_route, route_idx, dataset)
                    )

                    # -----------------------------------
                    # Reject infeasible
                    # -----------------------------------
                    if not math.isfinite(candidate_cost):
                        continue

                    # -----------------------------------
                    # Base score
                    # -----------------------------------
                    score = candidate_cost

                    # -----------------------------------
                    # Feasibility risk
                    # -----------------------------------
                    slack_risk, load_risk = _route_risk(
                        candidate_route,
                        route_idx,
                        dataset
                    )

                    score += scales["slack_risk_weight"] * slack_risk
                    score += scales["load_risk_weight"] * load_risk

                    # -----------------------------------
                    # Same-route penalty
                    # -----------------------------------
                    original_route = original_routes.get(node)

                    if (
                        original_route is not None
                        and route_idx == original_route
                    ):
                        score += same_route_penalty

                    # -----------------------------------
                    # Edge reconstruction penalty
                    # -----------------------------------
                    prev_node = (
                        route[pos - 1]
                        if pos > 0
                        else None
                    )

                    next_node = (
                        route[pos]
                        if pos < len(route)
                        else None
                    )

                    rebuilt_edges = 0

                    if prev_node is not None:

                        if (
                            (prev_node, node) in old_edge_pairs
                            or (node, prev_node) in old_edge_pairs
                        ):
                            rebuilt_edges += 1

                    if next_node is not None:

                        if (
                            (node, next_node) in old_edge_pairs
                            or (next_node, node) in old_edge_pairs
                        ):
                            rebuilt_edges += 1

                    score += (
                        rebuilt_edges
                        * edge_rebuild_penalty
                    )

                    # -----------------------------------
                    # Temporal coherence penalty
                    # -----------------------------------
                    score += (
                        temporal_penalty
                        * temporal_penalty_weight
                    )

                    candidate_moves.append(
                        (
                            score,
                            candidate_cost,
                            route_idx,
                            pos
                        )
                    )

            if (not candidate_moves) and forbid_empty_route_insert:
                for route_idx, route in enumerate(solution.routes):
                    if route:
                        route_center = sum(
                            (
                                dataset.tw_start[n]
                                + dataset.tw_end[n]
                            ) / 2.0
                            for n in route
                        ) / len(route)
                    else:
                        route_center = node_tw_center
                    temporal_penalty = abs(node_tw_center - route_center)
                    for pos in range(len(route) + 1):
                        candidate_route = route[:pos] + [node] + route[pos:]
                        candidate_cost = (
                            solution.cost
                            - route_costs[route_idx]
                            + marine_route_fitness(candidate_route, route_idx, dataset)
                        )
                        if not math.isfinite(candidate_cost):
                            continue
                        score = candidate_cost + temporal_penalty * temporal_penalty_weight
                        candidate_moves.append((score, candidate_cost, route_idx, pos))

            if not candidate_moves:
                continue

            # -----------------------------------
            # Sort by structural score
            # -----------------------------------
            candidate_moves.sort(
                key=lambda x: x[0]
            )

            primary = candidate_moves[0][0]

            secondary = (
                candidate_moves[1][0]
                if len(candidate_moves) > 1
                else primary + base_scale
            )

            third = (
                candidate_moves[2][0]
                if len(candidate_moves) > 2
                else secondary + base_scale
            )

            # -----------------------------------
            # Structural Regret-3
            # -----------------------------------
            regret = (
                (secondary + third)
                - 2.0 * primary
            )

            # -----------------------------------
            # Node selection
            # -----------------------------------
            if (
                regret > best_regret
                or (
                    math.isclose(
                        regret,
                        best_regret
                    )
                    and candidate_moves[0][1]
                    < best_primary_cost
                )
            ):

                best_regret = regret

                best_primary_cost = (
                    candidate_moves[0][1]
                )

                chosen_node = node

                (
                    _,
                    _,
                    chosen_route,
                    chosen_pos
                ) = candidate_moves[0]

        # -----------------------------------
        # No feasible insertion
        # -----------------------------------
        if chosen_node is None:
            break

        # -----------------------------------
        # Commit insertion
        # -----------------------------------
        _commit_insert_with_cache(
            solution,
            dataset,
            chosen_node,
            chosen_route,
            chosen_pos,
            route_costs,
        )

        removed.remove(chosen_node)

    return solution


def _estimate_route_fuel(route, route_idx, dataset):
    if route_idx >= len(dataset.fleets):
        return math.inf
    fleet = dataset.fleets[route_idx]
    speed = max(fleet["speed_kmh"], 1e-9)
    light_displacement = fleet["light_displacement_tons"]
    beta = config.FUEL_CONSUMPTION_RATE
    fuel = 0.0
    load = 0.0
    prev = "depot"
    for node in route:
        if prev == "depot":
            dist = dataset.dist_depot_to_point(node)
        else:
            dist = dataset.dist_point_to_point(prev, node)
        fuel += beta * dist * (light_displacement + load)
        load += dataset.weights[node]
        prev = node
    if route:
        dist_back = dataset.dist_point_to_depot(route[-1])
        fuel += beta * dist_back * (light_displacement + load)
    return fuel


def fuel_regret_insert(solution, dataset, evaluate, removed, old_cost=None, **kwargs):
    _refresh_solution_cost(solution, dataset, evaluate)
    route_costs = _route_cost_cache(solution, dataset)
    scales = get_operator_scales(dataset, old_cost=old_cost if old_cost is not None else solution.cost)
    removed = list(removed)
    forbid_empty_route_insert = bool(kwargs.get("forbid_empty_route_insert", False))
    while removed:
        best_node = None
        best_route = None
        best_pos = None
        best_regret = -math.inf
        best_score = math.inf
        for node in removed:
            scored = []
            has_non_empty_route = any(len(r) > 0 for r in solution.routes)
            for route_idx, route in enumerate(solution.routes):
                if forbid_empty_route_insert and has_non_empty_route and len(route) == 0:
                    continue
                base_fuel = _estimate_route_fuel(route, route_idx, dataset)
                for pos in range(len(route) + 1):
                    new_route = route[:pos] + [node] + route[pos:]
                    new_fuel = _estimate_route_fuel(new_route, route_idx, dataset)
                    delta_fuel_liters = new_fuel - base_fuel
                    delta_fuel_cost = scales["fuel_cost_per_liter"] * delta_fuel_liters
                    slack_risk, load_risk = _route_risk(new_route, route_idx, dataset)
                    score = (
                        delta_fuel_cost
                        + scales["load_risk_weight"] * load_risk
                        + scales["slack_risk_weight"] * slack_risk
                    )
                    scored.append((score, route_idx, pos))
            if (not scored) and forbid_empty_route_insert:
                for route_idx, route in enumerate(solution.routes):
                    base_fuel = _estimate_route_fuel(route, route_idx, dataset)
                    for pos in range(len(route) + 1):
                        new_route = route[:pos] + [node] + route[pos:]
                        new_fuel = _estimate_route_fuel(new_route, route_idx, dataset)
                        delta_fuel_liters = new_fuel - base_fuel
                        delta_fuel_cost = scales["fuel_cost_per_liter"] * delta_fuel_liters
                        slack_risk, load_risk = _route_risk(new_route, route_idx, dataset)
                        score = (
                            delta_fuel_cost
                            + scales["load_risk_weight"] * load_risk
                            + scales["slack_risk_weight"] * slack_risk
                        )
                        scored.append((score, route_idx, pos))
            if not scored:
                continue
            scored.sort(key=lambda x: x[0])
            s1 = scored[0][0]
            s2 = scored[1][0] if len(scored) > 1 else s1 + max(old_cost or 1000.0, 1.0)
            regret = s2 - s1
            if regret > best_regret or (math.isclose(regret, best_regret) and s1 < best_score):
                best_regret = regret
                best_score = s1
                best_node = node
                _, best_route, best_pos = scored[0]
        if best_node is None:
            break
        _commit_insert_with_cache(solution, dataset, best_node, best_route, best_pos, route_costs)
        removed.remove(best_node)
    return solution


def _candidate_rank(solution, dataset):
    feasible = solution_is_feasible(solution.routes, dataset)
    return (0 if feasible else 1, float(solution.cost))


def _select_conflict_route(solution, dataset):
    report = route_constraint_report(solution.routes, dataset)
    best_idx = None
    best_score = 0.0
    for vessel in report["vessels"]:
        service_points = int(vessel.get("service_points", 0))
        if service_points <= 1:
            continue
        cap = max(float(vessel.get("capacity", 0.0)), 1e-9)
        overload = max(0.0, float(vessel.get("load", 0.0)) - cap) / cap
        tw_violation = max(0.0, float(vessel.get("time_window_violation", 0.0)))
        score = 4.0 * overload + tw_violation
        if score > best_score:
            best_score = score
            best_idx = int(vessel.get("vessel_index", 0)) - 1
    return best_idx


def _select_conflict_node(route, route_idx, dataset):
    if not route or route_idx >= len(dataset.fleets):
        return None
    fleet = dataset.fleets[route_idx]
    speed = max(fleet["speed_kmh"], 1e-9)
    capacity = max(fleet["capacity_tons"], 1e-9)
    route_load = sum(dataset.weights[node] for node in route)
    overload_ratio = max(0.0, route_load - capacity) / capacity

    time = float(getattr(config, "WORK_START_TIME", 8.0))
    prev = "depot"
    scored = []
    for node in route:
        dist = dataset.dist_depot_to_point(node) if prev == "depot" else dataset.dist_point_to_point(prev, node)
        arrival = time + dist / speed
        tw_start = dataset.tw_start[node]
        tw_end = dataset.tw_end[node]
        lateness = max(0.0, arrival - tw_end)
        effective = max(arrival, tw_start)
        slack = tw_end - effective
        score = 8.0 * lateness + max(0.0, -slack) + overload_ratio * dataset.weights[node]
        scored.append((score, node))
        time = effective + dataset.service_times[node]
        prev = node
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][1]


def _polish_route_order(solution, dataset, evaluate, route_idx, max_passes=1):
    if route_idx is None or route_idx >= len(solution.routes):
        return solution
    route = solution.routes[route_idx]
    if len(route) <= 2:
        return solution

    evaluate(solution, dataset)
    for _ in range(max_passes):
        improved = False
        current_cost = solution.cost
        current_route_cost = marine_route_fitness(route, route_idx, dataset)
        for old_pos in range(len(route)):
            node = route[old_pos]
            base_route = route[:old_pos] + route[old_pos + 1:]
            best_route = None
            best_cost = current_cost
            for new_pos in range(len(base_route) + 1):
                if new_pos == old_pos:
                    continue
                trial_route = base_route[:]
                trial_route.insert(new_pos, node)
                trial_cost = (
                    current_cost
                    - current_route_cost
                    + marine_route_fitness(trial_route, route_idx, dataset)
                )
                if trial_cost < best_cost - 1e-9:
                    best_cost = trial_cost
                    best_route = trial_route
            if best_route is not None:
                solution.routes[route_idx] = best_route
                solution.cost = best_cost
                route = solution.routes[route_idx]
                current_cost = solution.cost
                current_route_cost = marine_route_fitness(route, route_idx, dataset)
                improved = True
                break
        if not improved:
            break
    return solution


def _polish_conflict_routes(solution, dataset, evaluate, max_routes=2):
    report = route_constraint_report(solution.routes, dataset)
    scored = []
    for vessel in report["vessels"]:
        idx = int(vessel.get("vessel_index", 0)) - 1
        if idx < 0 or idx >= len(solution.routes) or len(solution.routes[idx]) <= 2:
            continue
        cap = max(float(vessel.get("capacity", 0.0)), 1e-9)
        overload = max(0.0, float(vessel.get("load", 0.0)) - cap) / cap
        tw_violation = max(0.0, float(vessel.get("time_window_violation", 0.0)))
        score = 4.0 * overload + tw_violation
        if score > 0:
            scored.append((score, idx))
    scored.sort(reverse=True)
    for _, idx in scored[:max_routes]:
        _polish_route_order(solution, dataset, evaluate, idx, max_passes=1)
    return solution


def _route_relatedness_to_nodes(route, nodes, dataset):
    if not route or not nodes:
        return 1e9
    max_dist = max(
        (dataset.dist_point_to_point(a, b) for a in route for b in nodes),
        default=1.0,
    )
    max_tw = max(
        (
            abs((dataset.tw_start[a] + dataset.tw_end[a]) - (dataset.tw_start[b] + dataset.tw_end[b]))
            for a in route
            for b in nodes
        ),
        default=1.0,
    )
    related = []
    for a in route:
        a_center = dataset.tw_start[a] + dataset.tw_end[a]
        best = float("inf")
        for b in nodes:
            b_center = dataset.tw_start[b] + dataset.tw_end[b]
            dist_part = dataset.dist_point_to_point(a, b) / max(max_dist, 1e-9)
            tw_part = abs(a_center - b_center) / max(max_tw, 1e-9)
            best = min(best, 0.70 * dist_part + 0.30 * tw_part)
        related.append(best)
    return sum(related) / len(related)


def _route_outlier_score(route, route_idx, node, removed_nodes, dataset):
    if not route:
        return 0.0
    route_center = sum(dataset.tw_start[n] + dataset.tw_end[n] for n in route) / max(1, len(route))
    node_center = dataset.tw_start[node] + dataset.tw_end[node]
    temporal_outlier = abs(node_center - route_center)
    if len(route) > 1:
        avg_dist = sum(dataset.dist_point_to_point(node, other) for other in route if other != node) / (len(route) - 1)
    else:
        avg_dist = dataset.dist_depot_to_point(node)
    merge_closeness = 0.0
    if removed_nodes:
        distances = [dataset.dist_point_to_point(node, r) for r in removed_nodes if r != node]
        if distances:
            merge_closeness = 1.0 / (min(distances) + 1e-6)
    return temporal_outlier + 0.03 * avg_dist - 10.0 * merge_closeness


def _eject_route_outliers(solution, dataset, route_indices, removed_nodes, max_eject):
    ejected = []
    for route_idx in route_indices:
        if max_eject <= 0:
            break
        if route_idx >= len(solution.routes):
            continue
        route = solution.routes[route_idx]
        if len(route) <= 2:
            continue
        n_eject = min(2, max_eject, max(1, len(route) // 4))
        scored = [
            (_route_outlier_score(route, route_idx, node, removed_nodes, dataset), node)
            for node in route
        ]
        scored.sort(reverse=True)
        for _, node in scored[:n_eject]:
            if node in solution.routes[route_idx]:
                solution.routes[route_idx].remove(node)
                ejected.append(node)
                max_eject -= 1
            if max_eject <= 0:
                break
    return ejected


def _restricted_insertion_score(solution, dataset, evaluate, node, route_idx, pos, old_cost=None):
    """Insertion score for local route rebuild.

    A route-elimination move is only useful if the recipient routes are rebuilt
    coherently. Plain regret over all routes tends to snap back or create heavy
    TW violations. This score keeps the search local while still accounting for
    load/TW risk.
    """
    trial = solution.copy()
    trial.routes[route_idx].insert(pos, node)
    evaluate(trial, dataset)
    slack_risk, load_risk = _route_risk(trial.routes[route_idx], route_idx, dataset)
    base = trial.cost if math.isfinite(trial.cost) else max(old_cost or 1.0, 1.0) * 8.0
    return base + 450.0 * slack_risk + 220.0 * load_risk, trial.cost


def _restricted_regret_rebuild(solution, dataset, evaluate, pool, route_indices, old_cost=None, order_seed=None):
    """Rebuild a small set of routes from a node pool using regret-2.

    This is intentionally not a generic repair over the whole solution. The
    deleted route stays closed, and only the selected recipient routes are
    rebuilt. That makes the action a real consolidation attempt instead of a
    noisy local insertion.
    """
    remaining = list(pool)
    if order_seed == "tw":
        remaining.sort(key=lambda n: ((dataset.tw_start[n] + dataset.tw_end[n]) / 2.0, dataset.weights[n]))
    elif order_seed == "weight":
        remaining.sort(key=lambda n: dataset.weights[n], reverse=True)
    elif order_seed == "distance":
        remaining.sort(key=lambda n: dataset.dist_depot_to_point(n), reverse=True)

    allowed = [idx for idx in route_indices if 0 <= idx < len(solution.routes)]
    while remaining and allowed:
        best_node = None
        best_route = None
        best_pos = None
        best_regret = -math.inf
        best_primary = math.inf

        for node in remaining:
            scored = []
            for route_idx in allowed:
                route = solution.routes[route_idx]
                for pos in range(len(route) + 1):
                    score, raw_cost = _restricted_insertion_score(
                        solution, dataset, evaluate, node, route_idx, pos, old_cost=old_cost
                    )
                    scored.append((score, raw_cost, route_idx, pos))
            if not scored:
                continue
            scored.sort(key=lambda x: x[0])
            primary = scored[0][0]
            secondary = scored[1][0] if len(scored) > 1 else primary + max(old_cost or 1000.0, 1000.0)
            regret = secondary - primary
            if regret > best_regret or (math.isclose(regret, best_regret) and primary < best_primary):
                best_regret = regret
                best_primary = primary
                best_node = node
                _, _, best_route, best_pos = scored[0]

        if best_node is None:
            break
        solution.routes[best_route].insert(best_pos, best_node)
        remaining.remove(best_node)
        evaluate(solution, dataset)

    return solution


def route_rebuild_regret_insert(solution, dataset, evaluate, removed, old_cost=None, **kwargs):
    """Multi-route rebuild macro for vessel consolidation.

    The previous compact repair tried to insert removed nodes one by one and
    routinely produced 5-7h of TW violation. This operator rebuilds the weakest
    route together with a few related recipient routes, which is the structural
    move needed to move from many light routes to fewer dense routes.
    """
    removed = list(removed)
    if not removed:
        return solution

    base = solution.copy()
    evaluate(base, dataset)

    route_scores = []
    for idx, route in enumerate(base.routes):
        if not route:
            continue
        related = _route_relatedness_to_nodes(route, removed, dataset)
        # Prefer recipient routes that are related but not already overloaded.
        if idx < len(dataset.fleets):
            cap = max(dataset.fleets[idx]["capacity_tons"], 1e-9)
            load_ratio = sum(dataset.weights[n] for n in route) / cap
        else:
            load_ratio = 1.0
        score = related + 0.25 * max(0.0, load_ratio - 0.82)
        route_scores.append((score, idx))
    route_scores.sort()

    max_routes = int(config.ALNS_Q_CONFIG.get("route_rebuild_max_routes", 4))
    min_routes = int(config.ALNS_Q_CONFIG.get("route_rebuild_min_routes", 2))
    candidate_indices = [idx for _, idx in route_scores[:max(1, max_routes)]]

    trials = []
    order_seeds = (None, "tw", "weight", "distance")
    for width in range(max(1, min_routes), max(1, len(candidate_indices)) + 1):
        recipients = candidate_indices[:width]
        if not recipients:
            continue
        pool = list(removed)
        trial_base = base.copy()
        for route_idx in recipients:
            pool.extend(trial_base.routes[route_idx])
            trial_base.routes[route_idx] = []
        # Rebuild each recipient set with several deterministic order priors.
        for seed in order_seeds:
            trial = trial_base.copy()
            _restricted_regret_rebuild(
                trial,
                dataset,
                evaluate,
                pool,
                recipients,
                old_cost=old_cost,
                order_seed=seed,
            )
            evaluate(trial, dataset)
            _polish_conflict_routes(trial, dataset, evaluate, max_routes=min(4, len(recipients)))
            evaluate(trial, dataset)
            trials.append(trial)

    # Safety fallback: if the local rebuild over-constrains the recipient set,
    # return the best classic no-empty-route repair instead of poisoning RL with
    # systematically awful candidates.
    fallback_kwargs = dict(kwargs)
    fallback_kwargs["forbid_empty_route_insert"] = True
    for repair in (regret_insert, structural_regret3_insert, temporal_corridor_regret):
        trial = solution.copy()
        repair(trial, dataset, evaluate, removed, old_cost=old_cost, **fallback_kwargs)
        evaluate(trial, dataset)
        _polish_conflict_routes(trial, dataset, evaluate, max_routes=3)
        evaluate(trial, dataset)
        trials.append(trial)

    if not trials:
        return base
    return min(trials, key=lambda cand: _candidate_rank(cand, dataset))


def route_elimination_chain_insert(solution, dataset, evaluate, removed, old_cost=None, **kwargs):
    """Macro repair for route elimination.

    The action is deliberately larger than a normal repair: it tries to close a
    route, ejects a few route-outlier nodes from likely recipient routes, then
    rebuilds the affected subgraph. This gives RL a meaningful structural action
    to learn instead of asking one-step regret insertion to solve route
    consolidation alone.
    """
    removed = list(removed)
    if not removed:
        return solution

    base_kwargs = dict(kwargs)
    base_kwargs["forbid_empty_route_insert"] = True
    base = solution.copy()
    evaluate(base, dataset)

    route_scores = []
    for idx, route in enumerate(base.routes):
        if route:
            score = _route_relatedness_to_nodes(route, removed, dataset)
            route_scores.append((score, idx))
    route_scores.sort()
    candidate_limit = int(config.ALNS_Q_CONFIG.get("route_chain_candidate_routes", 4))
    candidate_routes = [idx for _, idx in route_scores[:max(1, candidate_limit)]]

    max_eject = int(config.ALNS_Q_CONFIG.get("route_chain_max_eject", 5))
    trials = []
    repair_sequence = (structural_regret3_insert, temporal_corridor_regret, regret_insert, fuel_regret_insert)
    eject_budgets = sorted(set([0, max(1, max_eject // 2), max_eject]))

    for eject_budget in eject_budgets:
        for repair in repair_sequence:
            trial = base.copy()
            extra = _eject_route_outliers(trial, dataset, candidate_routes, removed, eject_budget)
            pool = removed + extra
            local_kwargs = dict(base_kwargs)
            original_routes = dict(local_kwargs.get("original_routes") or {})
            for node in extra:
                original_routes.setdefault(node, None)
            local_kwargs["original_routes"] = original_routes
            repair(trial, dataset, evaluate, pool, old_cost=old_cost, **local_kwargs)
            evaluate(trial, dataset)
            _polish_conflict_routes(trial, dataset, evaluate, max_routes=3)
            evaluate(trial, dataset)
            trials.append(trial)

    return min(trials, key=lambda cand: _candidate_rank(cand, dataset)) if trials else base


def compact_regret_insert(solution, dataset, evaluate, removed, old_cost=None, **kwargs):
    """Route-compaction repair for route-drop moves.

    It first reinserts removed nodes without opening an empty route. If that
    creates a mildly bad route, it performs a small bounded relocation loop on
    the most violated route. This gives route elimination a feasible bridge
    without hardcoding any dataset-specific target structure.
    """
    removed = list(removed)
    if not removed:
        return solution

    base_kwargs = dict(kwargs)
    base_kwargs["forbid_empty_route_insert"] = True
    base_repairs = (regret_insert, structural_regret3_insert, temporal_corridor_regret)
    candidates = []
    for repair in base_repairs:
        cand = solution.copy()
        repair(cand, dataset, evaluate, removed, old_cost=old_cost, **base_kwargs)
        evaluate(cand, dataset)
        _polish_conflict_routes(cand, dataset, evaluate, max_routes=2)
        evaluate(cand, dataset)
        candidates.append(cand)

    best = min(candidates, key=lambda cand: _candidate_rank(cand, dataset))
    current = best.copy()
    best_seen = best.copy()

    max_steps = int(config.ALNS_Q_CONFIG.get("compact_repair_steps", 5))
    for _ in range(max_steps):
        if solution_is_feasible(current.routes, dataset):
            break
        route_idx = _select_conflict_route(current, dataset)
        if route_idx is None or route_idx >= len(current.routes):
            break
        node = _select_conflict_node(current.routes[route_idx], route_idx, dataset)
        if node is None:
            break
        current.routes[route_idx].remove(node)

        local_kwargs = dict(base_kwargs)
        original_routes = dict(local_kwargs.get("original_routes") or {})
        original_routes[node] = route_idx
        local_kwargs["original_routes"] = original_routes
        structural_regret3_insert(current, dataset, evaluate, [node], old_cost=old_cost, **local_kwargs)
        evaluate(current, dataset)
        _polish_conflict_routes(current, dataset, evaluate, max_routes=2)
        evaluate(current, dataset)

        if _candidate_rank(current, dataset) < _candidate_rank(best_seen, dataset):
            best_seen = current.copy()

    return best_seen
