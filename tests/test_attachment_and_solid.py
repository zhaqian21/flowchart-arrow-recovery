"""Unit tests for extended endpoint attachment and unified solid-arrow crossing recovery."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recovery_attachment import attach_endpoint_extended
from recovery_endpoints import orient_route
from recovery_solid import propose_solid_routes


@dataclass
class _DummyNode:
    label: str
    bbox: tuple
    contour: np.ndarray
    uid: str


@dataclass
class _DummyInputs:
    original_rgb: np.ndarray
    ink: np.ndarray
    nodes: list
    scale: float = 2.0
    registration_shift_px: tuple = (0.0, 0.0)


@dataclass
class _DummyRoute:
    points: np.ndarray
    dash_length: float
    stroke_width: float
    color: tuple | None = (30, 30, 30)


def _box_node(label, x0, y0, x1, y1, uid):
    contour = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return _DummyNode(label=label, bbox=(x0, y0, x1, y1), contour=contour, uid=uid)


class AttachmentAndSolidTests(unittest.TestCase):
    def test_native_node_fallback_recovers_missing_svg_box(self):
        # Original PNG has both Source [20..80, 70..130] and Target [220..280, 70..130] boxes,
        # but predicted SVG omitted the Target box (only Source is in inputs.nodes!).
        img = np.full((200, 300, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (20, 70), (80, 130), (40, 40, 40), 2, cv2.LINE_AA)
        cv2.rectangle(img, (220, 70), (280, 130), (220, 234, 254), -1)
        cv2.rectangle(img, (220, 70), (280, 130), (40, 40, 40), 2, cv2.LINE_AA)
        # Draw dashed arrow from Source -> Target (native_node fallback is enabled for dashed routes)
        for x in range(86, 200, 14):
            cv2.line(img, (x, 100), (min(x + 8, 200), 100), (30, 30, 30), 2, cv2.LINE_AA)
        tip = np.array([[217, 100], [203, 94], [203, 106]], dtype=np.int32)
        cv2.fillConvexPoly(img, tip, (30, 30, 30), cv2.LINE_AA)

        ink = img.min(axis=2) < 235
        nodes_missing_target = [_box_node("Source", 20, 70, 80, 130, "n0")]
        inputs = _DummyInputs(original_rgb=img, ink=ink, nodes=nodes_missing_target, scale=2.0)
        pts = np.array([[90.0, 100.0], [150.0, 100.0], [200.0, 100.0]], dtype=float)
        route = _DummyRoute(points=pts, dash_length=8.0, stroke_width=2.0, color=(30, 30, 30))

        # Without extended_attachment, orient_route must abstain because Target is missing in SVG
        self.assertIsNone(orient_route(route, inputs, orientation="learned", native_rgb=img, extended_attachment=False))

        # With extended_attachment, native PNG fallback recovers the missing Target node!
        res = orient_route(route, inputs, orientation="learned", native_rgb=img, extended_attachment=True)
        self.assertIsNotNone(res)
        self.assertEqual(res.source, "Source")
        self.assertEqual(res.evidence["target_attach_mode"], "native_node")
        self.assertNotEqual(res.source_id, res.target_id)

    def test_solid_recovery_stitches_missing_arrow_across_crossing(self):
        # Two solid arrows crossing at (150, 150):
        # 1) Vertical arrow Top -> Bottom (already in predicted_ink)
        # 2) Horizontal arrow Left -> Right (missing from predicted_ink, cut in two by the vertical arrow!)
        img = np.full((300, 300, 3), 255, dtype=np.uint8)
        pred = np.full((300, 300, 3), 255, dtype=np.uint8)
        node_mask = np.zeros((300, 300), dtype=bool)

        # Draw 4 boxes
        boxes = [
            ("Left", 10, 120, 60, 180),
            ("Right", 240, 120, 290, 180),
            ("Top", 120, 10, 180, 60),
            ("Bottom", 120, 240, 180, 290),
        ]
        nodes = []
        for idx, (lbl, x0, y0, x1, y1) in enumerate(boxes):
            cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 40), 2)
            cv2.rectangle(pred, (x0, y0), (x1, y1), (40, 40, 40), 2)
            node_mask[y0:y1 + 1, x0:x1 + 1] = True
            nodes.append(_box_node(lbl, x0, y0, x1, y1, f"n{idx}"))

        # Vertical arrow present in BOTH original and predicted
        cv2.line(img, (150, 62), (150, 232), (20, 20, 20), 2, cv2.LINE_AA)
        cv2.fillConvexPoly(img, np.array([[150, 239], [144, 225], [156, 225]], np.int32), (20, 20, 20), cv2.LINE_AA)
        cv2.line(pred, (150, 62), (150, 232), (20, 20, 20), 2, cv2.LINE_AA)
        cv2.fillConvexPoly(pred, np.array([[150, 239], [144, 225], [156, 225]], np.int32), (20, 20, 20), cv2.LINE_AA)

        # Horizontal solid arrow (blue) ONLY in original (missing in predicted!)
        blue = (50, 100, 210)
        cv2.line(img, (62, 150), (232, 150), blue, 2, cv2.LINE_AA)
        cv2.fillConvexPoly(img, np.array([[239, 150], [225, 144], [225, 156]], np.int32), blue, cv2.LINE_AA)

        ink = img.min(axis=2) < 235
        pred_ink = pred.min(axis=2) < 235

        solid_routes = propose_solid_routes(ink, pred_ink, node_mask, rgb=img, scale=2.0)
        self.assertEqual(len(solid_routes), 1, f"Expected 1 stitched solid route across crossing, got {len(solid_routes)}")
        route = solid_routes[0]
        self.assertTrue(route.is_solid)
        # Span should cross x=150 cleanly from near x=62 to near x=232
        xs = route.points[:, 0]
        self.assertLess(xs.min(), 80.0)
        self.assertGreater(xs.max(), 215.0)

        # Orient end-to-end with learned ArrowheadNet!
        inputs = _DummyInputs(original_rgb=img, ink=ink, nodes=nodes, scale=2.0)
        directed = orient_route(route, inputs, orientation="learned", native_rgb=img, extended_attachment=True)
        self.assertIsNotNone(directed)
        self.assertEqual((directed.source, directed.target), ("Left", "Right"))


if __name__ == "__main__":
    unittest.main()
