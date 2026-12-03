"""Geometry and interface invariants for the independent GroupFlow strategy."""

import copy
import importlib.util
import math
from pathlib import Path
import sys
import unittest

from shapely.geometry import box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path[:0] = [str(REPO_ROOT / "iccad2026contest"), str(REPO_ROOT)]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "groupflow_under_test", ROOT / "traditional/experiments/versions/v002_groupflow/my_optimizer.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GroupFlowTests(unittest.TestCase):
    def assert_geometry(self, positions, areas, rigid=()):
        self.assertEqual(len(positions), len(areas))
        polygons = []
        for i, (x, y, w, h) in enumerate(positions):
            self.assertTrue(all(math.isfinite(v) for v in (x, y, w, h)))
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            if i not in rigid:
                self.assertLessEqual(abs(w * h - areas[i]) / areas[i], 0.01)
            polygons.append(box(x, y, x + w, y + h))
        for i in range(len(polygons)):
            for j in range(i):
                self.assertLessEqual(polygons[i].intersection(polygons[j]).area, 1e-8)

    def test_all_preplaced_including_negative_coordinates_are_unchanged(self):
        targets = [[-6, -3, 2, 2], [4, 7, 3, 1]]
        constraints = [[1, 1, 0, 0, 0], [0, 1, 0, 0, 0]]
        result = module.MyOptimizer().solve(2, [4, 3], [], [], [], constraints, targets)
        self.assertEqual(result, [tuple(p) for p in targets])
        self.assert_geometry(result, [4, 3], rigid=(0, 1))

    def test_group_is_connected_and_compatible_mib_shapes_match(self):
        constraints = [[1, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]]
        targets = [[-1, -1, 2, 2], [-1] * 4, [-1] * 4]
        result = module.MyOptimizer().solve(3, [4] * 3, [], [], [], constraints, targets)
        self.assert_geometry(result, [4] * 3, rigid=(0,))
        self.assertEqual(result[0][2:], (2, 2))
        self.assertEqual(len({p[2:] for p in result}), 1)
        union = unary_union([box(x, y, x + w, y + h) for x, y, w, h in result])
        self.assertEqual(union.geom_type, "Polygon")

    def test_incompatible_mib_never_overrides_area_or_fixed_preplacement(self):
        constraints = [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0],
                       [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]]
        targets = [[-4, -2, 2, 2], [-1, -1, 1, 6], [-1] * 4, [-1] * 4]
        result = module.MyOptimizer().solve(4, [4, 6, 1, 16], [], [], [], constraints, targets)
        self.assert_geometry(result, [4, 6, 1, 16], rigid=(0, 1))
        self.assertEqual(result[0], tuple(targets[0]))
        self.assertEqual(result[1][2:], (1, 6))

    def test_deterministic_reuse_and_inputs_are_not_modified(self):
        solver = module.MyOptimizer()
        args = (3, [4, 9, 1], [[0, 1, 2], [-1, -1, -1]],
                [[0, 2, 1]], [[8, 1]], [[0, 0, 0, 0, 0] for _ in range(3)], None)
        original = copy.deepcopy(args)
        first = solver.solve(*args)
        solver.solve(1, [1], [], [], [], [[0, 0, 0, 0, 0]], None)
        self.assertEqual(solver.solve(*args), first)
        self.assertEqual(args, original)
        self.assert_geometry(first, args[1])


if __name__ == "__main__":
    unittest.main()
