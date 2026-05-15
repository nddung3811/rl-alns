import math
import random
import config
from .scales import get_operator_scales


def insertion_cost(solution, dataset, evaluate, node, route_idx, pos):
    temp = solution.copy()

    if route_idx >= len(temp.routes):
        return math.inf

    temp.routes[route_idx].insert(pos, node)

    evaluate(temp, dataset)
    return temp.cost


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
    temp = solution.copy()

    if route_idx >= len(temp.routes):
        return math.inf, math.inf

    temp.routes[route_idx].insert(pos, node)

    evaluate(temp, dataset)

    candidate_route_idx = route_idx

    slack_risk, load_risk = _route_risk(
        temp.routes[candidate_route_idx],
        candidate_route_idx,
        dataset
    )

    score = temp.cost + 300.0 * slack_risk + 150.0 * load_risk
    return score, temp.cost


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
    for node in removed:
        route_idx, pos, _ = best_insertion_position(
            solution,
            dataset,
            evaluate,
            node
        )

        solution.routes[route_idx].insert(pos, node)

    return solution


def regret_insert(solution, dataset, evaluate, removed, **kwargs):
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

            if (not costs) and forbid_empty_route_insert:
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

        solution.routes[best_route].insert(best_pos, best_node)

        removed.remove(best_node)

    return solution


def noise_insert(solution, dataset, evaluate, removed, noise_level=0.05, **kwargs):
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

        solution.routes[best_route].insert(best_pos, node)

    return solution


def regret3_insert(solution, dataset, evaluate, removed, **kwargs):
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

        solution.routes[best_route].insert(best_pos, best_node)

        removed.remove(best_node)

    return solution


def smart_regret_insert(solution, dataset, evaluate, removed, **kwargs):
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

        solution.routes[chosen_route].insert(chosen_pos, chosen_node)

        removed.remove(chosen_node)

    return solution


def pair_insert(solution, dataset, evaluate, removed, **kwargs):
    if not removed:
        return solution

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

            solution.routes[route_idx].insert(pos, node)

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
                        temp = solution.copy()
                        temp.routes[route_idx].insert(pos, n1)
                        temp.routes[route_idx].insert(pos + 1, n2)
                        evaluate(temp, dataset)

                        if temp.cost < best_cost:
                            best_cost = temp.cost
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

            solution.routes[route_idx].insert(pos, node)

            continue

        n1, n2 = best_pair

        solution.routes[best_route].insert(best_pos, n1)
        solution.routes[best_route].insert(best_pos + 1, n2)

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
                    # Base insertion cost
                    temp = partial_solution.copy()
                    temp.routes[ri].insert(pos, node)
                    evaluate_solution(temp, dataset)
                    
                    base_cost = temp.cost - partial_solution.cost
                    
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
                        temp = partial_solution.copy()
                        temp.routes[ri].insert(pos, node)
                        evaluate_solution(temp, dataset)
                        base_cost = temp.cost - partial_solution.cost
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
            partial_solution.routes[best_route_idx].insert(best_pos, best_node)
            removed.remove(best_node)
            evaluate_solution(partial_solution, dataset)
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

                    temp = solution.copy()

                    temp.routes[route_idx].insert(
                        pos,
                        node
                    )

                    evaluate(temp, dataset)

                    # -----------------------------------
                    # Reject infeasible
                    # -----------------------------------
                    if not math.isfinite(temp.cost):
                        continue

                    # -----------------------------------
                    # Base score
                    # -----------------------------------
                    score = temp.cost

                    # -----------------------------------
                    # Feasibility risk
                    # -----------------------------------
                    slack_risk, load_risk = _route_risk(
                        temp.routes[route_idx],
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
                            temp.cost,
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
                        temp = solution.copy()
                        temp.routes[route_idx].insert(pos, node)
                        evaluate(temp, dataset)
                        if not math.isfinite(temp.cost):
                            continue
                        score = temp.cost + temporal_penalty * temporal_penalty_weight
                        candidate_moves.append((score, temp.cost, route_idx, pos))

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
        solution.routes[chosen_route].insert(
            chosen_pos,
            chosen_node
        )
        evaluate(solution, dataset)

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
                    temp = solution.copy()
                    temp.routes[route_idx].insert(pos, node)
                    evaluate(temp, dataset)
                    new_route = temp.routes[route_idx]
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
                        temp = solution.copy()
                        temp.routes[route_idx].insert(pos, node)
                        evaluate(temp, dataset)
                        new_route = temp.routes[route_idx]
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
        solution.routes[best_route].insert(best_pos, best_node)
        removed.remove(best_node)
        evaluate(solution, dataset)
    return solution
