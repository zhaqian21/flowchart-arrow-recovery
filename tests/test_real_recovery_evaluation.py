"""Regression tests for partial audits and paired crossing scores."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_real_recovery import pending_review, score_review, summarize


class RealAuditTest(unittest.TestCase):
    def setUp(self):
        self.evidence = dict(
            reference=dict(edges={"a": {"labels": ["A", "B"]}, "b": {"labels": ["C", "D"]}},
                           pairs=[["a", "b"]]),
            catalog=[{"number": 1, "ports": ["a", "b"], "points": [[0, 0], [100, 100]]}],
            added={"v1": [], "v2": [{"source": "C", "target": "D", "d": "M 0 100 L 100 0"}]})
        self.review = pending_review(self.evidence, "digest")

    def test_empty_collection_and_pending_votes_are_unknown(self):
        summary = summarize([dict(archive_status="missing", target_edges=2, target_pairs=1)])
        self.assertIsNone(summary["original_whole_shaft_missing_rate"])
        self.assertFalse(summary["methods"]["v2"]["additions_fully_audited"])
        self.assertEqual(summary["methods"]["original"]["edges_unresolved"], 2)
        score = score_review(self.evidence, self.review)
        self.assertIsNone(score["methods"]["original"]["target_edges"]["a"])
        self.assertEqual(self.review["original"]["a"]["suggested_shafts"], [1])

    def test_new_directed_edge_recovers_geometric_crossing(self):
        self.review["original"]["a"].update(status="present", shaft=1, note="Observed A to B")
        self.review["original"]["b"].update(status="missing_shaft", note="Inspected all connected shafts")
        partial = score_review(self.evidence, self.review)
        self.assertEqual(partial["methods"]["original"]["crossing_pairs"], [False])
        self.assertEqual(partial["methods"]["v2"]["crossing_pairs"], [None])
        self.review["additions"]["v2"][0].update(status="correct_new", reference_edge="b", note="Verified ports")
        score = score_review(self.evidence, self.review)
        summary = summarize([dict(archive_status="available", **score)])
        self.assertEqual(summary["original_whole_shaft_missing_rate"], .5)
        self.assertEqual(score["methods"]["v1"]["crossing_pairs"], [False])
        self.assertEqual(score["methods"]["v2"]["crossing_pairs"], [True])

    def test_failed_generation_does_not_inflate_missing_shaft_frequency(self):
        self.review["original"]["a"].update(status="present", shaft=1, note="A to B")
        self.review["original"]["b"].update(status="missing_shaft", note="No C to D shaft")
        valid = dict(archive_status="available", **score_review(self.evidence, self.review))
        failed = dict(archive_status="generation_error", target_edges=2, target_pairs=1)
        summary = summarize([valid, failed])
        self.assertEqual(summary["archive_status_counts"]["generation_error"], 1)
        self.assertEqual(summary["evaluable_target_edges"], 2)
        self.assertEqual(summary["missing_shaft_rate_on_valid_svgs"], .5)
        self.assertIsNone(summary["original_whole_shaft_missing_rate"])

    def test_repeated_new_edge_requires_duplicate_adjudication(self):
        self.review["original"]["b"].update(status="missing_shaft", note="No matching original shaft")
        arrow = self.evidence["added"]["v2"][0]
        vote = dict(status="correct_new", reference_edge="b", note="Inspected")
        self.evidence["added"]["v2"] = [arrow, arrow]
        self.review["additions"]["v2"] = [vote, vote.copy()]
        with self.assertRaises(ValueError):
            score_review(self.evidence, self.review)
        self.review["additions"]["v2"][1]["status"] = "duplicate"
        counts = score_review(self.evidence, self.review)["methods"]["v2"]["additions"]
        self.assertEqual((counts["correct_new"], counts["duplicate"]), (1, 1))
