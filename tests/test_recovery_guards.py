"""Independent controls for hallucinated text boxes, port gaps and parallel arrows."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import resvg_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_inputs import Node, load_inputs
from recovery_guards import verify_nodes, match_port
from recover_arrows import already_drawn


class GuardTests(unittest.TestCase):
    def test_edge_annotation_box_needs_raster_contour(self):
        for font, shift, zoom in ((9, 0, 2), (13, 2, 3), (18, -2, 1)):
            with self.subTest(font=font), tempfile.TemporaryDirectory() as temp:
                prefix = '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="170">'
                nodes = ('<rect x="20" y="70" width="90" height="40" fill="white" stroke="black"/>'
                         '<ellipse cx="400" cy="90" rx="65" ry="18" fill="#dceeff" stroke="#1b7699"/>'
                         f'<g font-size="{font}"><text x="45" y="95">Origin</text>'
                         '<text x="360" y="95">Destination</text><text x="200" y="84">handling</text></g>')
                shaft = '<path d="M110 90H335" stroke="black" stroke-dasharray="6 4"/>'
                source = prefix + nodes + shaft + '</svg>'
                fake = f'<rect x="{196+shift}" y="{84-font}" width="92" height="{font+4}" fill="none" stroke="black"/>'
                prediction = prefix + fake + nodes + shaft + '</svg>'
                png, svg = Path(temp) / "input.png", Path(temp) / "prediction.svg"
                png.write_bytes(resvg_py.svg_to_bytes(svg_string=source, zoom=zoom, background="#ffffff"))
                svg.write_text(prediction, encoding="utf-8")
                inputs = load_inputs(png, svg)
                self.assertIn("handling", [n.label for n in inputs.nodes])
                before = inputs.node_mask.copy()
                evidence = verify_nodes(png, inputs)
                self.assertEqual({n.label for n in inputs.nodes}, {"Origin", "Destination"})
                self.assertFalse(next(r["accepted"] for r in evidence if r["label"] == "handling"))
                self.assertLess(inputs.node_mask.sum(), before.sum())

    def test_port_gap_is_independent_of_dash_period_and_reversed_edges(self):
        for width, gap, pitch in ((1, 10, 2), (2, 13, 3), (1, 16, 2)):
            with self.subTest(width=width, gap=gap):
                nodes = []
                for x, label in ((0, "A"), (240, "B")):
                    contour = np.array([[x,30],[x+60,30],[x+60,90],[x,90]], dtype="float32")
                    nodes.append(Node(label, (x,30,x+60,90), contour))
                inputs = SimpleNamespace(nodes=nodes, scale=1., ink=np.zeros((120,310), bool),
                                         node_mask=np.zeros((120,310), bool))
                proposed = [[60,60],[240,60]]
                arrow = SimpleNamespace(source="A", target="B", points=proposed)
                route = SimpleNamespace(stroke_width=width, pitch=pitch)
                existing = np.array([[60+gap,63],[235,63]], dtype=float)
                self.assertFalse(already_drawn(arrow, route, inputs, [existing]))
                self.assertTrue(already_drawn(arrow, route, inputs, [existing], port_dedup=True))
                self.assertFalse(already_drawn(arrow, route, inputs, [existing[::-1]], port_dedup=True))
                inputs.ink[62:65,60:241] = True
                inputs.ink[59:62,60:241] = True
                # Independently supported lines with wider lateral separation.
                other = np.array([[60,72],[240,72]], dtype=float)
                inputs.ink[71:74,60:241] = True
                self.assertFalse(already_drawn(arrow, route, inputs, [other], port_dedup=True))

    def test_competing_nodes_leave_a_port_ambiguous(self):
        nodes = []
        for y, name in ((20,"first"), (42,"second")):
            c = np.array([[10,y],[40,y],[40,y+20],[10,y+20]],dtype="float32")
            nodes.append(Node(name,(10,y,40,y+20),c))
        self.assertIsNone(match_port(np.array([[43,41],[63,41]]),nodes,1,1))


if __name__ == "__main__":
    unittest.main()
