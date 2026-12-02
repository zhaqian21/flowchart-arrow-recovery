"""Independent partial-border controls, with no dataset node coordinates."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import resvg_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from recovery_inputs import load_inputs
from recovery_boundary import BoundaryEvidence


class BoundaryEvidenceTests(unittest.TestCase):
    def check_case(self, outline, source_outline=None, extras='', zoom=2):
        prefix = '<svg xmlns="http://www.w3.org/2000/svg" width="260" height="160">'
        text = '<text x="100" y="85" font-size="14">Stage</text>'
        source = prefix + (outline if source_outline is None else source_outline) + text + extras + '</svg>'
        prediction = prefix + outline + text + extras + '</svg>'
        with tempfile.TemporaryDirectory() as tmp:
            png, svg = Path(tmp)/'source.png', Path(tmp)/'prediction.svg'
            png.write_bytes(resvg_py.svg_to_bytes(svg_string=source, zoom=zoom, background='#ffffff'))
            svg.write_text(prediction, encoding='utf-8')
            inputs = load_inputs(png, svg)
            node = next(n for n in inputs.nodes if n.label == 'Stage')
            mask = inputs.node_mask.copy()
            nodes = list(inputs.nodes)
            result = BoundaryEvidence(png, inputs).check(node)
            self.assertTrue(np.array_equal(inputs.node_mask, mask))
            self.assertEqual([id(n) for n in inputs.nodes], [id(n) for n in nodes])
            return result

    def test_rect_ellipse_and_diamond_have_partial_boundary_support(self):
        outlines = [
            '<rect x="70" y="55" width="120" height="50" fill="white" stroke="#333"/>',
            '<ellipse cx="130" cy="80" rx="65" ry="25" fill="#e9f4fb" stroke="#578699"/>',
            '<polygon points="130,50 205,80 130,110 55,80" fill="#fffde5" stroke="#d9c884"/>']
        for outline in outlines:
            with self.subTest(outline=outline):
                self.assertEqual(self.check_case(outline)['status'], 'supported')

    def test_missing_closed_loop_does_not_reject_a_real_node(self):
        outline = '<rect x="70" y="55" width="120" height="50" fill="none" stroke="#333"/>'
        broken = '<path d="M70 65V55H120 M145 55H190V105H70V90" fill="none" stroke="#333"/>'
        self.assertNotEqual(self.check_case(outline, broken)['status'], 'contradicted')

    def test_pale_border_is_not_clear_background(self):
        outline = '<rect x="70" y="55" width="120" height="50" fill="white" stroke="#eeeeee"/>'
        for zoom in (1, 3):
            with self.subTest(zoom=zoom):
                self.assertNotEqual(self.check_case(outline, zoom=zoom)['status'], 'contradicted')

    def test_visible_background_contradicts_annotation_frame(self):
        outline = '<rect x="70" y="55" width="120" height="50" fill="none" stroke="#333"/>'
        self.assertEqual(self.check_case(outline, '')['status'], 'contradicted')

    def test_collinear_incoming_and_outgoing_lines_preserve_small_node(self):
        outline = '<rect x="90" y="65" width="70" height="30" fill="white" stroke="#333"/>'
        extras = '<path d="M10 80H90M160 80H250" fill="none" stroke="#333" stroke-dasharray="6 4"/>'
        self.assertNotEqual(self.check_case(outline, extras=extras)['status'], 'contradicted')


if __name__ == '__main__':
    unittest.main()
