"""Exercise the native menu order with exactly the frozen stopping criterion."""
from project.ml.initial_placement.experiments.versions.v160_ecbl_room_q import my_optimizer as frozen


class MenuOrder:
    budget = 12

    def choose(self, features, available, remaining):
        return int(available.argmax())


class MyOptimizer(frozen.MyOptimizer):
    def __init__(self, verbose=False):
        super().__init__(verbose)
        assert self.room_policy.budget == MenuOrder.budget
        self.room_policy = MenuOrder()
