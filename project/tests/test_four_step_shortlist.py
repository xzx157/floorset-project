from types import SimpleNamespace
import unittest

from project.ml.layout_refinement.experiments.versions.v064_four_step_shortlist.search import (
    BOUNDARY, GROUPING, diverse_indices,
)
from project.ml.layout_refinement.experiments.versions.v065_four_step_a_ranker.train import (
    LABEL_SLOTS, SCALES, fresh_selection, training_ranks,
)


def candidates(priorities):
    nodes = []
    for boundary, grouping in priorities:
        features = [0.] * (max(BOUNDARY, GROUPING) + 1)
        features[BOUNDARY] = boundary
        features[GROUPING] = grouping
        nodes.append(SimpleNamespace(snapshot=SimpleNamespace(features=features)))
    return nodes


class FourStepShortlistTest(unittest.TestCase):
    def test_soft_slots_can_find_candidates_past_the_raw_prefix(self):
        nodes = candidates([(4, 5), (3, 5), (4, 2), (1, 5), (3, 0)])
        self.assertEqual(diverse_indices(nodes), ((0, 3, 4), (0, 3, 4)))

    def test_collisions_refill_in_raw_order_and_break_ties_in_raw_order(self):
        nodes = candidates([(0, 3), (0, 4), (2, 1), (1, 0), (1, 0)])
        self.assertEqual(diverse_indices(nodes), ((0, 3, 1), (0, 0, 3)))
        repeated = candidates([(3, 3), (3, 4), (4, 3), (0, 0)])
        self.assertEqual(diverse_indices(repeated), ((0, 3, 1), (0, 3, 3)))

    def test_short_or_empty_pools_keep_all_available_candidates(self):
        self.assertEqual(diverse_indices([]), ((), ()))
        self.assertEqual(diverse_indices(candidates([(1, 1), (1, 1)])), ((0, 1), (0, 0, 0)))

    def test_training_labels_cover_both_shortlists_and_tail_at_fixed_count(self):
        menu = SimpleNamespace(candidates=range(100), raw=(0, 1, 2), diversified=(0, 20, 10))
        ranks = training_ranks(menu)
        self.assertEqual(len(set(ranks)), LABEL_SLOTS)
        self.assertEqual(ranks[:5], (0, 1, 2, 20, 10))
        self.assertIn(99, ranks)

    def test_validation_groups_exclude_the_diagnostic_layouts(self):
        records = [{"blocks": size, "sha256": str(size)} for size in SCALES]
        indices = [(i, row) for i in range(len(records)) for row in range(2)]
        dataset = SimpleNamespace(records=records, indices=indices)
        selected = fresh_selection(dataset, 1, 10, {f"{size}:0" for size in SCALES})
        self.assertEqual(selected, [(i, 1) for i in range(len(records))])


if __name__ == "__main__":
    unittest.main()
