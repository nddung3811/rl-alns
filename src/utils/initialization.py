import math
import random
from typing import List


def create_random_solution(dataset) -> List[int]:
    """
    Create random solution: permutation of actual debris point indices from dataset.
    
    Args:
        dataset: MarineDataset instance with debris_indices attribute
    
    Returns:
        List of debris IDs (e.g., [1, 2, 3, ...] for dataset rows)
    """
    debris_points = dataset.debris_indices[:]
    random.shuffle(debris_points)
    return debris_points


def _best_feasible_insertion(solution, dataset, evaluate, node):
    from src.utils.fitness import is_route_feasible

    best_feasible = None
    best_fallback = None

    from src.utils.fitness import marine_fitness_routes
    base_cost = solution.cost if solution.cost is not None else evaluate(solution, dataset)

    for route_idx, route in enumerate(solution.routes):
        for pos in range(len(route) + 1):
            test_route = route[:pos] + [node] + route[pos:]
            test_routes = list(solution.routes)
            test_routes[route_idx] = test_route
            
            cost = marine_fitness_routes(test_routes, dataset)
            
            route_is_feasible = is_route_feasible(
                test_route,
                dataset.fleets[route_idx],
                dataset
            )

            move = (cost, route_idx, pos)
            if route_is_feasible:
                if best_feasible is None or move[0] < best_feasible[0]:
                    best_feasible = move
            elif best_fallback is None or move[0] < best_fallback[0]:
                best_fallback = move

    return best_feasible or best_fallback


def _construct_feasibility_first_solution(dataset, evaluate, seed_order, remaining_order):
    from src.algorithms.solution import Solution
    from src.utils.fitness import solution_is_feasible

    fleet_count = len(dataset.fleets)
    solution = Solution([[] for _ in range(fleet_count)])
    evaluate(solution, dataset)

    seed_nodes = list(seed_order[: min(fleet_count, len(seed_order))])
    seeded = set()

    for node in seed_nodes:
        move = _best_feasible_insertion(solution, dataset, evaluate, node)
        if move is None:
            continue
        _, route_idx, pos = move
        solution.routes[route_idx].insert(pos, node)
        seeded.add(node)
        evaluate(solution, dataset)

    for node in remaining_order:
        if node in seeded:
            continue
        move = _best_feasible_insertion(solution, dataset, evaluate, node)
        if move is None:
            continue
        _, route_idx, pos = move
        solution.routes[route_idx].insert(pos, node)
        evaluate(solution, dataset)

    return solution, solution_is_feasible(solution.routes, dataset)


def construct_initial_solution(dataset, evaluate):
    from src.algorithms.solution import Solution
    from src.algorithms.repair import smart_regret_insert
    from src.utils.fitness import solution_is_feasible

    nodes = list(dataset.debris_indices)
    fleet_count = len(dataset.fleets)
    if not nodes:
        solution = Solution([[] for _ in range(fleet_count)])
        evaluate(solution, dataset)
        return solution

    avg_capacity = (
        sum(fleet["capacity_tons"] for fleet in dataset.fleets) / max(fleet_count, 1)
    )
    total_weight = sum(dataset.weights[node] for node in nodes)
    estimated_routes = max(
        2,
        int(math.ceil(total_weight / max(0.82 * avg_capacity, 1e-9)))
    )
    seed_count = min(fleet_count, max(3, estimated_routes, len(nodes) // 10))
    seed_count = min(seed_count, len(nodes))

    primary_seed_order = sorted(
        nodes,
        key=lambda node: (
            -dataset.dist_depot_to_point(node),
            dataset.tw_end[node],
            -dataset.weights[node],
        )
    )
    primary_remaining_order = sorted(
        nodes,
        key=lambda node: (
            dataset.tw_end[node],
            -dataset.weights[node],
            -dataset.dist_depot_to_point(node),
        )
    )
    alternate_seed_order = sorted(
        nodes,
        key=lambda node: (
            dataset.tw_end[node],
            -dataset.weights[node],
            -dataset.dist_depot_to_point(node),
        )
    )
    alternate_remaining_order = sorted(
        nodes,
        key=lambda node: (
            -dataset.weights[node],
            dataset.tw_end[node],
            dataset.dist_depot_to_point(node),
        )
    )

    candidate_orders = [
        (primary_seed_order, primary_remaining_order),
        (alternate_seed_order, primary_remaining_order),
        (primary_seed_order, alternate_remaining_order),
    ]

    shuffled_nodes = nodes[:]
    random.shuffle(shuffled_nodes)
    candidate_orders.append((shuffled_nodes, shuffled_nodes[:]))

    best_solution = None
    best_is_feasible = False
    best_cost = math.inf

    for seed_order, remaining_order in candidate_orders:
        feasibility_solution, feasibility_ok = _construct_feasibility_first_solution(
            dataset,
            evaluate,
            seed_order,
            remaining_order,
        )
        if feasibility_ok:
            if (not best_is_feasible) or feasibility_solution.cost < best_cost:
                best_solution = feasibility_solution
                best_is_feasible = True
                best_cost = feasibility_solution.cost

        seed_nodes = seed_order[:seed_count]
        seed_set = set(seed_nodes)
        remaining = [node for node in remaining_order if node not in seed_set]

        initial_routes = [[] for _ in range(fleet_count)]
        for route_idx, node in enumerate(seed_nodes):
            initial_routes[route_idx] = [node]

        solution = Solution(initial_routes)
        evaluate(solution, dataset)
        solution = smart_regret_insert(solution, dataset, evaluate, remaining)
        evaluate(solution, dataset)

        is_feasible = solution_is_feasible(solution.routes, dataset)
        if is_feasible and (not best_is_feasible or solution.cost < best_cost):
            best_solution = solution
            best_is_feasible = True
            best_cost = solution.cost
        elif not best_is_feasible and solution.cost < best_cost:
            best_solution = solution
            best_cost = solution.cost

    return best_solution
