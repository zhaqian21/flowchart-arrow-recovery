"""Synthetic, topology-controlled fixtures for interrupted dash chains."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_trace import propose_routes


def dashes(im, start, end):
    start, end = np.array(start), np.array(end)
    length = np.linalg.norm(end - start)
    direction = (end - start) / length
    draw = ImageDraw.Draw(im)
    for t in np.arange(0, length, 12):
        draw.line([tuple(start + t * direction),
                   tuple(start + min(t + 7, length) * direction)], fill=255, width=3)


def ink_routes(source, predicted):
    return propose_routes(np.asarray(source, dtype=bool), np.asarray(predicted, dtype=bool),
                          np.zeros((source.height, source.width), dtype=bool))


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.source = Image.new("L", (600, 360))
        self.pred = self.source.copy()

    def test_crossing_with_interrupted_dash_components(self):
        # Connected ink across the crossing consumes several normally distinct
        # dashes. The shaft's directional evidence continues through this zone.
        dashes(self.source, (35, 160), (560, 160))
        for im in (self.source, self.pred):
            ImageDraw.Draw(im).line((295, 25, 295, 330), fill=255, width=3)
        ImageDraw.Draw(self.source).line((254, 160, 330, 160), fill=255, width=3)
        routes = ink_routes(self.source, self.pred)
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0].bridges, 1)
        self.assertGreater(np.ptp(routes[0].points[:, 0]), 500)
        self.assertEqual(ink_routes(self.source, self.source), [])

    def test_blank_gap_is_not_evidence(self):
        dashes(self.source, (35, 160), (248, 160))
        dashes(self.source, (340, 160), (560, 160))
        routes = ink_routes(self.source, self.pred)
        self.assertEqual(len(routes), 2)
        self.assertFalse(any(r.bridges for r in routes))

    def test_asymmetric_turn_with_an_annotation(self):
        # A level approach enters a bend with increasing curvature, leaves
        # the bend along a diagonal and touches a box's outline. Its chord
        # sits inside the tangent cone but does not bisect it.
        source = Image.new("L", (970, 470))
        predicted = Image.new("L", source.size)
        dashes(source, (30, 120), (401, 120))
        t = np.linspace(0, 1, 150)
        curve = np.column_stack([401+100*t, 120+15*t**4])
        dashes(source, (501, 135), (900, 374.4))
        ImageDraw.Draw(source).line([tuple(p) for p in curve], fill=255, width=3)
        for im in (predicted, source):
            ImageDraw.Draw(im).rectangle((440, 34, 444, 149), outline=255, width=2)
        mask = np.zeros((source.height, source.width), dtype=bool)
        mask[115:128, 440:445] = True
        routes = propose_routes(np.asarray(source, dtype=bool),
                                np.asarray(predicted, dtype=bool), mask)
        self.assertEqual(len(routes), 1)
        self.assertGreater(np.ptp(routes[0].points[:, 0]), 845)
        self.assertEqual(routes[0].bridges, 1)
        self.assertAlmostEqual(routes[0].pitch, 12., delta=1.)

    def test_parallel_lanes_do_not_switch_through_touch(self):
        dashes(self.source, (35, 160), (250, 160))
        dashes(self.source, (340, 173), (560, 173))
        # Another dark shape touches both lanes. A filled connecting corridor
        # alone must not justify a lateral hop onto a separate track.
        ImageDraw.Draw(self.source).line((250, 160, 340, 173), fill=255, width=6)
        routes = ink_routes(self.source, self.pred)
        self.assertEqual(len(routes), 2)
        self.assertFalse(any(r.bridges for r in routes))

    def test_two_arms_touch_at_corner(self):
        dashes(self.source, (45, 150), (280, 150))
        dashes(self.source, (280, 150), (300, 330))
        routes = ink_routes(self.source, self.pred)
        self.assertTrue(routes)
        self.assertFalse(any(r.bridges for r in routes))


if __name__ == "__main__":
    unittest.main()
