class Solution:

    def __init__(self, routes):

        # routes dang:
        # [
        #   [5,2,9],
        #   [3,7],
        #   [1,4]
        # ]

        self.routes = [r[:] for r in routes]

        self.cost = None
        self.fleets = None
        self._removed_context = {}
        self._destroy_size = 0
        self._destroy_name = ""

    def copy(self):

        new_routes = [r[:] for r in self.routes]

        s = Solution(new_routes)

        s.cost = self.cost
        s.fleets = self.fleets
        s._removed_context = dict(getattr(self, "_removed_context", {}))
        s._destroy_size = int(getattr(self, "_destroy_size", 0))
        s._destroy_name = str(getattr(self, "_destroy_name", ""))

        return s

    def all_nodes(self):

        nodes = []

        for r in self.routes:

            nodes.extend(r)

        return nodes

    def remove_empty_routes(self):
        self.routes = [r for r in self.routes if r]

    def __str__(self):

        txt = ""

        for i, r in enumerate(self.routes):

            txt += f"Route {i}: {r}\n"

        txt += f"Cost = {self.cost}"

        return txt
