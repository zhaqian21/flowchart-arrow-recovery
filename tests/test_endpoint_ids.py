"""Display text must not collapse two separate connection endpoints."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_inputs import Node, _layout
from recovery_endpoints import _node_attachment, node_identity, orient_route


class EndpointIdentityTests(unittest.TestCase):
    @staticmethod
    def nodes(labels=("Repeat", "Repeat"), explicit=True):
        result = []
        for index, (x, label) in enumerate(zip((10, 150), labels, strict=True)):
            contour = np.array([[x, 20], [x+30, 20], [x+30, 60], [x, 60]], dtype="float32")
            result.append(Node(label, (x, 20, x+30, 60), contour,
                               uid=f"outline-{index}" if explicit else ""))
        return result

    def test_svg_ids_are_distinct_and_do_not_depend_on_display_text(self):
        def markup(left, right):
            return ET.fromstring(
                '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="80">'
                '<rect x="10" y="20" width="30" height="40"/>'
                '<rect x="150" y="20" width="30" height="40"/>'
                f'<text x="15" y="45" font-size="12">{left}</text>'
                f'<text x="155" y="45" font-size="12">{right}</text></svg>')
        repeated, _ = _layout(markup("Repeat", "Repeat"), 1, (0, 0))
        renamed, _ = _layout(markup("Start", "Finish"), 2, (0, 0))
        self.assertEqual([n.uid for n in repeated], ["node-0", "node-1"])
        self.assertEqual([n.uid for n in repeated], [n.uid for n in renamed])
        self.assertEqual([n.label for n in repeated], ["Repeat", "Repeat"])

    def test_legacy_nodes_get_distinct_fallback_ids(self):
        nodes = self.nodes(explicit=False)
        first = _node_attachment(nodes, np.array([44., 40.]), np.array([-1., 0.]), 12, 1)
        second = _node_attachment(nodes, np.array([146., 40.]), np.array([1., 0.]), 12, 1)
        self.assertEqual(first[3], "legacy-node-0")
        self.assertEqual(second[3], "legacy-node-1")
        self.assertEqual(node_identity(nodes[0], 0), first[3])

    def test_same_text_endpoints_are_distinct_and_keep_geometry(self):
        route = SimpleNamespace(points=np.array([[44., 40.], [75., 40.], [110., 40.], [144., 40.]]),
                                dash_length=6., stroke_width=1., color=None)

        def right_tip(inputs, route, origin, direction):
            return (.9, np.array([150., 40.])) if direction[0] > 0 else None

        with patch("recovery_endpoints._arrow_tip", side_effect=right_tip):
            repeated = orient_route(route, SimpleNamespace(nodes=self.nodes(), scale=1))
            renamed = orient_route(route, SimpleNamespace(nodes=self.nodes(("Start", "Finish")), scale=1))
            legacy = orient_route(route, SimpleNamespace(nodes=self.nodes(explicit=False), scale=1))
        self.assertIsNotNone(repeated)
        self.assertEqual((repeated.source, repeated.target), ("Repeat", "Repeat"))
        self.assertEqual((repeated.source_id, repeated.target_id), ("outline-0", "outline-1"))
        self.assertEqual(repeated.points, renamed.points)
        self.assertEqual(repeated.evidence, renamed.evidence)
        self.assertEqual((legacy.source_id, legacy.target_id), ("legacy-node-0", "legacy-node-1"))


if __name__ == "__main__":
    unittest.main()
