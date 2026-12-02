"""Counterexamples for shaft extent and masked-but-distant competitors."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_inputs import Node
from recovery_ownership import StrokeOwnership
from recovery_trace import Dash


class OwnershipGeometryTests(unittest.TestCase):
    def test_short_fragment_cannot_explain_long_shafts(self):
        inputs = SimpleNamespace(node_mask=np.zeros((200, 200), dtype=bool))
        dashes = [Dash(np.array([x, 50.]), np.array([1., 0.]), 3., 1., None)
                  for x in (40., 45., 50., 55.)]
        ownership = StrokeOwnership(dashes, inputs)
        self.assertEqual(len(ownership.tracks), 1)
        # A wide search corridor may tolerate layout drift, but must not
        # extend a 15-pixel observed fragment over a 55-pixel SVG shaft.
        for y in (50., 54.):
            with self.subTest(y=y):
                match, _ = ownership.associate(np.array([[20., y], [75., y]]), 25., 1.)
                self.assertIsNone(match)
        match, _ = ownership.associate(np.array([[40., 50.], [55., 50.]]), 25., 1.)
        self.assertEqual(match, 0)

    def test_masked_distant_shaft_does_not_block_another_route(self):
        mask = np.zeros((180, 160), dtype="uint8")
        nodes = []
        for x, label in ((0, "A"), (62, "B")):
            contour = np.array([[x, 20], [x+60, 20], [x+60, 80], [x, 80]], dtype="float32")
            cv2.fillPoly(mask, [contour.astype(int)], 1)
            nodes.append(Node(label, (x, 20, x+60, 80), contour))
        ownership = StrokeOwnership([], SimpleNamespace(node_mask=mask.astype(bool), nodes=nodes, scale=1.))
        existing = np.array([[30., 50.], [90., 50.]])
        proposed = np.array([[30., 80.], [30., 140.], [90., 140.], [90., 80.]])
        self.assertLess(len(ownership.visible(existing)), 4)
        result = ownership.decide(SimpleNamespace(points=proposed), SimpleNamespace(stroke_width=1.), [existing])
        self.assertEqual(result["status"], "unrelated")

    def test_fragmented_candidate_cannot_borrow_neighboring_dash_ids(self):
        mask = np.zeros((140, 320), dtype="uint8")
        nodes = []
        for x, label in ((0, "A"), (240, "B")):
            contour = np.array([[x, 20], [x+60, 20], [x+60, 100], [x, 100]], dtype="float32")
            cv2.fillPoly(mask, [contour.astype(int)], 1)
            nodes.append(Node(label, (x, 20, x+60, 100), contour))
        dashes = [Dash(np.array([x, 50.]), np.array([1., 0.]), 6., 1., None)
                  for x in range(64, 235, 10)]
        first_own = len(dashes)
        dashes.extend(Dash(np.array([x, 60.]), np.array([1., 0.]), 6., 1., None)
                      for x in (64, 74, 84, 214, 224, 234))
        own_ids = tuple(range(first_own, len(dashes)))
        ownership = StrokeOwnership(dashes, SimpleNamespace(node_mask=mask.astype(bool), nodes=nodes, scale=1.))
        proposed = np.array([[60., 60.], [240., 60.]])
        existing = np.array([[60., 50.], [240., 50.]])
        result = ownership.decide(SimpleNamespace(points=proposed),
                                  SimpleNamespace(stroke_width=1., dash_ids=own_ids), [existing])
        # Raw three-dash fragments cannot yet establish an independent long
        # track. They must not be relabelled as the neighboring intact shaft.
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["comparisons"][0]["proposed_tracks"], [])


if __name__ == "__main__":
    unittest.main()
