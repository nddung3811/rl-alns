class Solution:

    def __init__(self, routes):

        # routes dạng:
        # [
        #   [5,2,9],
        #   [3,7],
        #   [1,4]
        # ]

        self.routes = [r[:] for r in routes]

        self.cost = None
        self.fleets = None

    def copy(self):

        new_routes = [r[:] for r in self.routes]

        s = Solution(new_routes)

        s.cost = self.cost

        return s


    def all_nodes(self):

        nodes = []

        for r in self.routes:

            nodes.extend(r)

        return nodes


    def remove_empty_routes(self):
        return None


    def __str__(self):

        txt = ""

        for i, r in enumerate(self.routes):

            txt += f"Route {i}: {r}\n"

        txt += f"Cost = {self.cost}"

        return txt
