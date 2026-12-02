"""Independent geometric fixtures, with no pilot images or expected labels."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_endpoints import orient_route
from recovery_trace import Route


def example(degrees=0, color=(0, 0, 0), heads=("end",)):
    angle = np.deg2rad(degrees)
    axis = np.array([np.cos(angle), np.sin(angle)])
    side = np.array([-axis[1], axis[0]])

    def along(t):
        return np.array([150., 150.]) + t * axis

    def pixels(xy):
        return tuple(map(int, np.rint(xy)))

    def node(label, distance):
        corners = np.array([along(distance) + x * axis + y * side
                            for x, y in ((-17,-21),(17,-21),(17,21),(-17,21))])
        return SimpleNamespace(label=label, contour=corners,
                               bbox=(*corners.min(0), *corners.max(0)))

    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    # The thin shaft is deliberately paler than the filled tip.
    shaft = tuple(round(255 - .56 * (255-c)) for c in color)
    points = []
    for t in range(-91, 77, 12):
        cv2.line(image, pixels(along(t)), pixels(along(t+7)), shaft, 2)
        points.extend((along(t), along(t+7)))
    for name in heads:
        sign = 1 if name == "end" else -1
        triangle = [along(sign*95), along(sign*80) + 6*side, along(sign*80) - 6*side]
        cv2.fillConvexPoly(image, np.rint(triangle).astype("int32"), color)
    route = Route(np.array(points), len(points)//2, 8., 2.3, 1., np.asarray(shaft))
    inputs = SimpleNamespace(ink=np.min(image, axis=2) < 230, original_rgb=image,
                             nodes=[node("left", -112), node("right", 112)], scale=2.)
    return route, inputs


class EndpointTests(unittest.TestCase):
    def test_variable_orientation_and_shade(self):
        for deg, color in [(0, (0, 0, 0)), (65, (31, 132, 203)), (145, (225, 90, 48))]:
            with self.subTest(degrees=deg, color=color):
                route, inputs = example(deg, color)
                for points in (route.points.copy(), route.points[::-1].copy()):
                    route.points = points
                    arrow = orient_route(route, inputs)
                    self.assertIsNotNone(arrow)
                    self.assertEqual((arrow.source, arrow.target), ("left", "right"))

    def test_no_visible_arrowhead(self):
        route, inputs = example(heads=())
        self.assertIsNone(orient_route(route, inputs))

    def test_arrowheads_at_both_ends(self):
        route, inputs = example(heads=("start", "end"))
        self.assertIsNone(orient_route(route, inputs))

    def test_equally_plausible_target_nodes(self):
        route, inputs = example()
        inputs.nodes.append(SimpleNamespace(**vars(inputs.nodes[-1])))
        inputs.nodes[-1].label = "overlapping"
        self.assertIsNone(orient_route(route, inputs))


if __name__ == "__main__":
    unittest.main()
