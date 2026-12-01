"""A continuous shaft alone must not erase an independent intermediate stop."""
from pathlib import Path
from itertools import product
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from recovery_inputs import Node
from recovery_terminal import terminal_evidence, _completion_upper_bound, _incoming_head
from recovery_trace import Dash


class TerminalEvidenceTests(unittest.TestCase):
    def fixture(self, *, incoming=False, masked=False, gap=False):
        rgb = np.full((180, 360, 3), 255, dtype='uint8')
        centers = np.arange(25., 336., 10.)
        pool = []
        for x in centers:
            cv2.line(rgb, (int(x-3), 90), (int(x+3), 90), (0, 0, 0), 2)
            if not gap or not 110 <= x <= 180:
                pool.append(Dash(np.array([x, 90.]), np.array([1., 0.]), 6., 2., None))
        if incoming:
            cv2.fillConvexPoly(rgb, np.array([[120, 90], [110, 85], [110, 95]]), (0, 0, 0))
        text = np.zeros(rgb.shape[:2], dtype='uint8')
        if masked:
            text[80:100, 105:120] = 1
        boundary = SimpleNamespace(white=Image.fromarray(rgb), factor=np.ones(2), offset=np.zeros(2),
                                   native_scale=1., text=text, inputs=SimpleNamespace(scale=1.))
        node = Node('irrelevant', (120., 65., 180., 115.),
                    np.array([[120,65], [180,65], [180,115], [120,115]], dtype='float32'), 'frame')
        arrow = SimpleNamespace(points=[[20.,90.], [340.,90.]])
        route = SimpleNamespace(stroke_width=2., dash_length=6., pitch=10., color=None,
                                dash_ids=tuple(range(len(pool))))
        return boundary, node, arrow, route, pool

    def test_visible_passage_uses_measured_dashes_on_all_three_parts(self):
        args = self.fixture()
        before = args[0].text.copy()
        result = terminal_evidence(*args)
        self.assertEqual(result['status'], 'pass_through')
        self.assertEqual(result['incoming_head']['status'], 'absent')
        self.assertGreaterEqual(result['interior_dashes'], 2)
        self.assertTrue(np.array_equal(args[0].text, before))

    def test_independent_incoming_arrowhead_overrides_a_longer_crossing_route(self):
        result = terminal_evidence(*self.fixture(incoming=True))
        self.assertEqual(result['status'], 'terminal')
        self.assertEqual(result['reasons'], ['independent_incoming_arrowhead'])

    def test_missing_head_under_text_is_unknown_not_absent(self):
        result = terminal_evidence(*self.fixture(masked=True))
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['incoming_head']['status'], 'unknown')
        self.assertIn('incoming_head_window_occluded', result['reasons'])

    def test_inferred_gap_is_not_measured_passage(self):
        result = terminal_evidence(*self.fixture(gap=True))
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['interior_dashes'], 0)
        self.assertIn('insufficient_independent_crossing_dashes', result['reasons'])
        self.assertIn('unsupported_gap_in_crossing', result['reasons'])

    def test_masked_pixels_do_not_hide_positive_incoming_head_evidence(self):
        result = terminal_evidence(*self.fixture(incoming=True, masked=True))
        self.assertEqual(result['status'], 'terminal')

    def test_partial_mask_does_not_hide_visible_evidence_against_every_head(self):
        args = self.fixture()
        args[0].text[110, 123] = 1
        result = terminal_evidence(*args)
        head = result['incoming_head']
        self.assertLess(head['visible_fraction'], 1.)
        self.assertLess(head['masked_completion_upper_bound'], .72)
        self.assertEqual(head['status'], 'absent')
        self.assertEqual(result['status'], 'pass_through')

    def test_image_boundary_cannot_certify_no_incoming_head(self):
        boundary, node, arrow, route, pool = self.fixture()
        node.contour[:, 0] -= 100
        node.bbox = (20., 65., 80., 115.)
        arrow.points[0][0] = 0.
        result = terminal_evidence(boundary, node, arrow, route, pool)
        self.assertEqual(result['incoming_head']['status'], 'unknown')
        self.assertFalse(result['incoming_head']['search_window_in_image'])

    def test_rotated_near_border_template_margin_is_not_silently_omitted(self):
        boundary = SimpleNamespace(white=Image.new('RGB', (400, 300), 'white'),
                                   factor=np.ones(2), offset=np.zeros(2), native_scale=1.,
                                   text=np.zeros((300, 400), dtype='uint8'))
        route = SimpleNamespace(stroke_width=2., color=None)
        angle = np.deg2rad(1.)
        result = _incoming_head(boundary, np.array([390., 150.]),
                                np.array([np.cos(angle), np.sin(angle)]), route)
        # A generic head rectangle fits, but a large template plus its margin
        # at an allowed apex extends past x=399 and is not fully searchable.
        self.assertEqual(result['status'], 'unknown')
        self.assertFalse(result['search_complete'])
        self.assertFalse(result['search_window_in_image'])

    def test_masked_completion_bound_matches_exhaustive_binary_completions(self):
        # Independently enumerate every 2x2 template, observation/mask state,
        # and completion; Pearson correlation supplies the reference maximum.
        for bits in product((0, 1), repeat=4):
            if len(set(bits)) == 1:
                continue
            template = np.array(bits, dtype='uint8').reshape(2, 2)
            for state in product((0, 1, 2), repeat=4):
                state = np.array(state).reshape(2, 2)
                ink, masked = state == 1, state == 2
                actual = float(_completion_upper_bound(ink, masked, template)[0, 0])
                scores = []
                for fill in product((0, 1), repeat=int(masked.sum())):
                    completed = ink.copy()
                    completed[masked] = fill
                    score = (float(np.corrcoef(completed.ravel(), template.ravel())[0, 1])
                             if completed.any() and not completed.all() else 0.)
                    scores.append(score)
                self.assertAlmostEqual(actual, max(scores), places=6)


if __name__ == '__main__':
    unittest.main()
