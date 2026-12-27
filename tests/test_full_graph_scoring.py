"""Regression checks for native annotation formats and paired scoring."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from compute_significance import _micro_scores, _paired_bootstrap_and_tests, _valid_only
from evaluate_full_graph import score_full_graph_batch
from evaluate_spatial_gt import _edge_tip_and_boxes, native_node_box
from evaluate_topology_and_breakdown import _nearest_gt_node


class FullGraphScoringTests(unittest.TestCase):
    def score(self, box_key="bbox_px", id_key="id", predictions=True):
        anno = {
            "nodes": [
                {"id": "A", box_key: [0, 0, 20, 20]},
                {"id": "B", box_key: [0, 180, 20, 200]},
                {"id": "C", box_key: [180, 0, 200, 20]},
                {"id": "D", box_key: [180, 180, 200, 200]},
            ],
            "edges": [
                {id_key: "first", "source": "A", "target": "D", "arrow_tip_px": [180, 180]},
                {id_key: "second", "source": "B", "target": "C", "arrow_tip_px": [180, 20]},
            ],
        }
        edges = [([20, 20], [180, 180]), ([20, 180], [180, 20])]
        raw = {"img": ((0, 0, 200, 200), edges)} if predictions else {}
        return score_full_graph_batch(
            raw, {}, [{"id": "sample", "image_sha256": "img"}], {"img": anno},
            {"img": (200, 200)}, {"sample": [("first", "second")]},
        )

    def test_native_aliases_match_the_same_edges_and_crossing(self):
        canonical = self.score()
        self.assertEqual((canonical["TP"], canonical["complete_crossings"]), (2, 1))
        for box_key in ("bbox_px", "bbox_xyxy_px", "native_bbox"):
            with self.subTest(box=box_key):
                self.assertEqual(self.score(box_key, "edge_id"), canonical)
                node = {box_key: [0, 0, 5, 5], "source_layout_bbox": [70, 80, 90, 100]}
                self.assertEqual(_nearest_gt_node(np.array([2, 2]), {"A": node}, 1), "A")
                _, _, source, target = _edge_tip_and_boxes(
                    {"source": "A", "target": "B"}, {"A": node, "B": node}
                )
                self.assertEqual((source, target), (node[box_key], node[box_key]))

    def test_layout_boxes_cannot_silently_replace_native_coordinates(self):
        self.assertIsNone(native_node_box({"source_layout_bbox": [1, 2, 3, 4]}))
        with self.assertRaisesRegex(ValueError, "Missing source geometry"):
            self.score("source_layout_bbox")
        with self.assertRaisesRegex(ValueError, "Invalid native_bbox"):
            native_node_box({"native_bbox": [4, 1, 0, 2]})
        with self.assertRaisesRegex(ValueError, "Missing reference edge"):
            self.score(id_key="unknown")

    def test_missing_prediction_is_retained_only_in_assigned_cohort(self):
        rows = [self.score(), self.score(predictions=False)]
        valid = _valid_only({"raw": rows})["raw"]
        self.assertEqual(_micro_scores(valid)["gt_edges"], 2)
        self.assertEqual(_micro_scores(rows)["gt_edges"], 4)
        self.assertEqual(_micro_scores(rows)["recall"], 0.5)

    def test_paired_analysis_rejects_mismatched_documents(self):
        doc = self.score()
        with self.assertRaisesRegex(ValueError, "same document"):
            _paired_bootstrap_and_tests([dict(doc, sha="x")], [dict(doc, sha="y")])

    def test_statistics_rank_exact_f1_and_count_crossings_by_document(self):
        raw = dict(self.score(), sha="paired", complete_crossings=0, TP=1)
        other = dict(self.score(), sha="other")
        # Both rows have the same displayed F1. Only the first document changes.
        after = dict(raw, TP=2, complete_crossings=1)
        result = _paired_bootstrap_and_tests([raw, other], [after, other], n_boot=100)
        self.assertEqual(result["F1_win_tie_loss"], [1, 1, 0])
        self.assertEqual(result["complete_crossings_win_tie_loss"], [1, 1, 0])
        self.assertEqual(result["sign_test_complete_crossings_p"], 0.5)
        self.assertEqual(result["micro_delta_F1_pp"], 25.0)
