"""Unit tests for corrective direction auditing of existing predicted SVG arrows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recovery_direction_audit import audit_and_flip_directions


@dataclass
class _DummyInputs:
    ink: np.ndarray
    scale: float = 2.0
    origin: tuple = (0.0, 0.0)
    registration_shift_px: tuple = (0.0, 0.0)

    def to_svg(self, point):
        return (point[0] / self.scale + self.origin[0], point[1] / self.scale + self.origin[1])


def _make_png_with_right_arrow():
    # Native 300x200 PNG with a clear filled arrow pointing RIGHT (80 -> 219)
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 70), (80, 130), (40, 40, 40), 2, cv2.LINE_AA)
    cv2.rectangle(img, (220, 70), (280, 130), (40, 40, 40), 2, cv2.LINE_AA)
    cv2.line(img, (82, 100), (210, 100), (25, 25, 25), 2, cv2.LINE_AA)
    cv2.fillConvexPoly(img, np.array([[219, 100], [204, 94], [204, 106]], np.int32), (25, 25, 25), cv2.LINE_AA)
    return img


def _make_svg(reversed_dir: bool) -> ET.Element:
    # Analysis canvas is 300x200 with scale=2 -> SVG viewBox is 150x100
    d = "M 109.5,50 L 41,50" if reversed_dir else "M 41,50 L 109.5,50"
    xml = f'''<svg xmlns="http://www.w3.org/2000/svg" width="150" height="100" viewBox="0 0 150 100">
      <defs>
        <marker id="tip" viewBox="0 0 8 6" refX="8" refY="3" markerWidth="8" markerHeight="6" orient="auto">
          <path d="M0 0 L8 3 L0 6 Z" fill="#191919"/>
        </marker>
      </defs>
      <path id="edge0" d="{d}" fill="none" stroke="#191919" stroke-width="1.2" marker-end="url(#tip)"/>
    </svg>'''
    return ET.fromstring(xml)


class DirectionAuditTests(unittest.TestCase):
    def test_flips_reversed_existing_svg_arrow(self):
        img = _make_png_with_right_arrow()
        inputs = _DummyInputs(ink=np.zeros((200, 300), dtype=bool), scale=2.0)
        root = _make_svg(reversed_dir=True)
        flips = audit_and_flip_directions(root, inputs, img)
        self.assertEqual(len(flips), 1)
        edge = [e for e in root.iter() if e.get("id") == "edge0"][0]
        self.assertEqual(edge.get("data-direction-flipped"), "true")
        self.assertTrue(edge.get("d").startswith("M 41") or edge.get("d").startswith("M 41.0"))

    def test_preserves_correctly_oriented_arrow(self):
        img = _make_png_with_right_arrow()
        inputs = _DummyInputs(ink=np.zeros((200, 300), dtype=bool), scale=2.0)
        root = _make_svg(reversed_dir=False)
        flips = audit_and_flip_directions(root, inputs, img)
        self.assertEqual(len(flips), 0)


if __name__ == "__main__":
    unittest.main()
