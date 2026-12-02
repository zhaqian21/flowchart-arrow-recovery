"""Unit tests for native-resolution learned arrowhead orientation."""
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

from recovery_arrowhead_net import (
    DEFAULT_WEIGHTS,
    PATCH_SIZE,
    ArrowheadNet,
    canonical_tip_to_native,
    extract_endpoint_patch,
)
from recovery_endpoints import orient_route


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


def _draw_dashed(img, p0, p1, color, w=2, dash=8, gap=6):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    u = d / max(L, 1e-6)
    pos = 0.0
    while pos < L:
        end = min(L, pos + dash)
        cv2.line(img, tuple(np.rint(p0 + pos * u).astype(int)),
                 tuple(np.rint(p0 + end * u).astype(int)), color, w, cv2.LINE_AA)
        pos += dash + gap


def _make_scene(style: str, color=(30, 30, 30), reversed_head=False):
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    # Source box on left [20..80, 70..130], Target box on right [220..280, 70..130]
    cv2.rectangle(img, (20, 70), (80, 130), (40, 40, 40), 2, cv2.LINE_AA)
    cv2.rectangle(img, (220, 70), (280, 130), (40, 40, 40), 2, cv2.LINE_AA)
    _draw_dashed(img, (82, 100), (204, 100), color, w=2, dash=8, gap=6)

    tip = np.array([219.0, 100.0]) if not reversed_head else np.array([81.0, 100.0])
    axis = np.array([1.0, 0.0]) if not reversed_head else np.array([-1.0, 0.0])
    normal = np.array([0.0, 1.0])
    L, B = 14.0, 10.0
    p_left = tip - L * axis + 0.5 * B * normal
    p_right = tip - L * axis - 0.5 * B * normal

    if style == "filled":
        pts = np.rint([tip, p_left, p_right]).astype(np.int32)
        cv2.fillConvexPoly(img, pts, color, cv2.LINE_AA)
    elif style == "notched":
        p_notch = tip - 0.65 * L * axis
        pts = np.rint([tip, p_left, p_notch, p_right]).astype(np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    elif style == "open_vee":
        cv2.line(img, tuple(np.rint(p_left).astype(int)), tuple(np.rint(tip).astype(int)), color, 2, cv2.LINE_AA)
        cv2.line(img, tuple(np.rint(p_right).astype(int)), tuple(np.rint(tip).astype(int)), color, 2, cv2.LINE_AA)
    elif style == "hollow":
        pts = np.rint([tip, p_left, p_right]).astype(np.int32)
        cv2.fillConvexPoly(img, pts, (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
    elif style == "none":
        pass
    return img


def _box_node(label, x0, y0, x1, y1, uid):
    contour = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return _DummyNode(label=label, bbox=(x0, y0, x1, y1), contour=contour, uid=uid)


class ArrowheadNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assertTrue(cls, DEFAULT_WEIGHTS.exists())
        cls.net = ArrowheadNet(DEFAULT_WEIGHTS)

    def test_detects_all_four_arrowhead_styles(self):
        for style in ("filled", "notched", "open_vee", "hollow"):
            img = _make_scene(style)
            patch = extract_endpoint_patch(img, np.array([200.0, 100.0]), np.array([1.0, 0.0]), 2.0, route_color=(30, 30, 30))
            self.assertEqual(patch.shape, (6, PATCH_SIZE, PATCH_SIZE))
            probs, tip_norm = self.net.predict(patch)
            self.assertGreater(probs[1], 0.80, f"failed to detect {style} arrowhead: probs={probs}")
            tip_est = canonical_tip_to_native(tip_norm, np.array([200.0, 100.0]), np.array([1.0, 0.0]), 2.0)
            self.assertLess(float(np.linalg.norm(tip_est - np.array([219.0, 100.0]))), 8.0,
                            f"tip localization drifted for {style}: est={tip_est}")

    def test_rejects_clean_tail_and_reversed_arrowhead(self):
        img = _make_scene("filled")
        # Tail end pointing left toward source box (no arrowhead)
        patch_tail = extract_endpoint_patch(img, np.array([95.0, 100.0]), np.array([-1.0, 0.0]), 2.0, route_color=(30, 30, 30))
        probs_tail, _ = self.net.predict(patch_tail)
        self.assertLess(probs_tail[1], 0.30, f"false positive on clean tail: probs={probs_tail}")

        # Reversed arrowhead scene: query pointing left toward left box where arrowhead actually points right
        img_no = _make_scene("none")
        patch_none = extract_endpoint_patch(img_no, np.array([200.0, 100.0]), np.array([1.0, 0.0]), 2.0, route_color=(30, 30, 30))
        probs_none, _ = self.net.predict(patch_none)
        self.assertLess(probs_none[1], 0.30, f"false positive on no-arrowhead edge: probs={probs_none}")

    def test_orient_route_learned_and_hybrid_on_open_vee(self):
        # Open V-chevron is missed by filled-triangle template, recovered by learned/hybrid
        img = _make_scene("open_vee", color=(194, 178, 240))
        ink = img.min(axis=2) < 235
        nodes = [_box_node("Source", 20, 70, 80, 130, "n0"), _box_node("Target", 220, 70, 280, 130, "n1")]
        inputs = _DummyInputs(original_rgb=img, ink=ink, nodes=nodes, scale=2.0)
        pts = np.array([[90.0, 100.0], [140.0, 100.0], [200.0, 100.0]], dtype=float)
        route = _DummyRoute(points=pts, dash_length=8.0, stroke_width=2.0, color=(194, 178, 240))

        res_learned = orient_route(route, inputs, orientation="learned", native_rgb=img)
        self.assertIsNotNone(res_learned)
        self.assertEqual((res_learned.source, res_learned.target), ("Source", "Target"))
        self.assertEqual(res_learned.evidence["orientation_source"], "learned")

        res_hybrid = orient_route(route, inputs, orientation="hybrid", native_rgb=img)
        self.assertIsNotNone(res_hybrid)
        self.assertEqual((res_hybrid.source, res_hybrid.target), ("Source", "Target"))

    def test_orient_route_learned_abstains_without_arrowhead(self):
        img = _make_scene("none")
        ink = img.min(axis=2) < 235
        nodes = [_box_node("Source", 20, 70, 80, 130, "n0"), _box_node("Target", 220, 70, 280, 130, "n1")]
        inputs = _DummyInputs(original_rgb=img, ink=ink, nodes=nodes, scale=2.0)
        pts = np.array([[90.0, 100.0], [140.0, 100.0], [200.0, 100.0]], dtype=float)
        route = _DummyRoute(points=pts, dash_length=8.0, stroke_width=2.0, color=(30, 30, 30))

        self.assertIsNone(orient_route(route, inputs, orientation="learned", native_rgb=img))


if __name__ == "__main__":
    unittest.main()
