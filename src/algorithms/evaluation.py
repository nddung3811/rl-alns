from src.utils.fitness import marine_fitness_routes


def evaluate_solution(solution, dataset):

    cost = marine_fitness_routes(
        solution.routes,
        dataset
    )

    solution.cost = cost

    return cost