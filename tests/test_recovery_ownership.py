"""End-to-end ownership controls distinguish a displaced copy from two shafts."""
from pathlib import Path
import sys
import tempfile
import unittest

import resvg_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_ownership_controls import documents, PAIR
from recover_arrows import recover


class OwnershipTests(unittest.TestCase):
    def run_case(self, kind, **parameters):
        case = dict(kind=kind, width=1.2, gap=24, offset=10, color="#333333")
        case.update(parameters)
        source, prediction, expected, _ = documents(case)
        with tempfile.TemporaryDirectory() as tmp:
            png, svg = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
            png.write_bytes(resvg_py.svg_to_bytes(svg_string=source, zoom=3, background="#ffffff"))
            svg.write_text(prediction, encoding="utf-8")
            _, report = recover(png, svg, extraction="native", stroke_dedup=True)
        return [(a["source"], a["target"]) for a in report["added"]], report, expected

    def test_displaced_copy_does_not_create_another_arrow(self):
        added, report, _ = self.run_case("duplicate")
        self.assertEqual(added, [])
        self.assertTrue(any(r["status"] == "duplicate" for r in report["stroke_decisions"]))

    def test_separate_parallel_strokes_are_preserved(self):
        added, report, expected = self.run_case("parallel")
        self.assertEqual(added, expected)
        self.assertTrue(any(r["status"] == "parallel" for r in report["stroke_decisions"]))

    def test_reverse_direction_is_a_different_connection(self):
        added, _, expected = self.run_case("reversed")
        self.assertEqual(added, expected)

    def test_missing_arrow_and_intact_diagram(self):
        for kind in ("missing", "intact"):
            with self.subTest(kind=kind):
                added, _, expected = self.run_case(kind)
                self.assertEqual(added, expected)

    def test_nearby_text_and_scattered_ink_are_not_an_independent_shaft(self):
        added, report, _ = self.run_case("noise")
        self.assertEqual(added, [])
        self.assertTrue(any(r["status"] == "duplicate" for r in report["stroke_decisions"]))

    def test_ambiguous_existing_shaft_is_deferred(self):
        added, report, _ = self.run_case("ambiguous")
        self.assertEqual(added, [])
        self.assertGreater(report["stages"]["deferred_duplicates"], 0)
        self.assertTrue(any(r["status"] == "uncertain" for r in report["stroke_decisions"]))


if __name__ == "__main__":
    unittest.main()
