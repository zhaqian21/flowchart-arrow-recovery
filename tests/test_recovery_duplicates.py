from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import resvg_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recover_arrows import already_drawn, recover
from recovery_inputs import Node


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.existing = np.array([[24, 34], [150, 34]], dtype=float)
        self.arrow = SimpleNamespace(source="one", target="two", points=[[24, 43], [150, 43]])
        self.route = SimpleNamespace(stroke_width=2, pitch=10)
        nodes = []
        for label, x in [("one", 4), ("two", 150)]:
            contour = np.array([[x,20],[x+20,20],[x+20,54],[x,54]], dtype="float32")
            nodes.append(Node(label, (x,20,x+20,54), contour))
        self.inputs = SimpleNamespace(nodes=nodes, ink=np.zeros((80,180), dtype=bool))
        self.inputs.ink[43,24:151] = True

    def test_displaced_copy_and_parallel_arrows(self):
        self.assertTrue(already_drawn(self.arrow,self.route,self.inputs,[self.existing]))
        self.inputs.ink[34,24:151] = True
        self.assertFalse(already_drawn(self.arrow,self.route,self.inputs,[self.existing]))

    def test_opposite_direction_is_distinct(self):
        self.assertFalse(already_drawn(self.arrow,self.route,self.inputs,[self.existing[::-1]]))

    def test_parallel_arrows_keep_their_own_endpoints(self):
        # Two equal-colour, equal-pitch shafts and four separate node boxes.
        # The arrows are a little over one dash period apart (16 vs 10 units).
        nodes = []
        paths = {}
        for y, source, target in ((44, "A", "C"), (60, "B", "D")):
            for x, label in ((12, source), (310, target)):
                nodes.append(f'<rect x="{x}" y="{y-7}" width="30" height="14" '
                             f'fill="white" stroke="black"/><text x="{x+15}" y="{y+3}" '
                             f'font-size="10" text-anchor="middle">{label}</text>')
            paths[source, target] = (f'<path d="M42 {y} H310" stroke="#222" stroke-width="1.5" '
                                     'stroke-dasharray="6 4" marker-end="url(#tip)"/>')

        def svg(without=None):
            return ('<svg xmlns="http://www.w3.org/2000/svg" width="360" height="104" '
                    'viewBox="0 0 360 104"><defs><marker id="tip" markerUnits="userSpaceOnUse" '
                    'markerWidth="9" markerHeight="7" refX="9" refY="3.5" orient="auto">'
                    '<path d="M0 0 L9 3.5 L0 7 Z" fill="#222"/></marker></defs>'
                    + "".join(nodes) + "".join(p for edge, p in paths.items() if edge != without)
                    + "</svg>")

        with tempfile.TemporaryDirectory() as tmp:
            png, prediction = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
            png.write_bytes(resvg_py.svg_to_bytes(svg_string=svg(), zoom=2, background="#ffffff"))
            for extraction in ("resized", "native"):
                for missing in (None, *paths):
                    with self.subTest(missing=missing, extraction=extraction):
                        prediction.write_text(svg(missing), encoding="utf-8")
                        _, report = recover(png, prediction, method="v2", extraction=extraction, tile_size=128,
                                             node_check=True, port_dedup=True)
                        added = [(a["source"], a["target"]) for a in report["added"]]
                        self.assertEqual(added, [] if missing is None else [missing])
