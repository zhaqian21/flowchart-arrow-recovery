import unittest
from xml.etree import ElementTree

from svg_output import IncompleteSVGError, finalize_svg


class FinalizeSVGTest(unittest.TestCase):
    def test_repairs_marker_viewboxes_from_graphviz_28(self):
        # Reduced from the four arrow marker tags in the failed conversion.
        starts = [
            f'<marker id="arrow-{color}" viewBox="0 0 24 16" '
            'refX="23" refY="8" markerWidth="12" markerHeight="8" '
            'markerUnits="userSpaceOnUse" orient="auto"'
            for color in ('purple', 'green', 'orange', 'black')
        ]
        opening = '<svg xmlns="http://www.w3.org/2000/svg"><defs>'
        closing = '</defs><path d="M0 0 L10 10" marker-end="url(#arrow-purple)"/></svg>'
        raw_svg = opening + ''.join(tag + ' viewBox="0 0 24 16"/>' for tag in starts) + closing
        expected_svg = opening + ''.join(tag + '/>' for tag in starts) + closing

        with self.assertRaisesRegex(ElementTree.ParseError, 'duplicate attribute'):
            ElementTree.fromstring(raw_svg)
        self.assertEqual(finalize_svg(raw_svg), (expected_svg, True))
        self.assertEqual(finalize_svg(expected_svg), (expected_svg, False))

    def test_leaves_valid_output_unchanged(self):
        svg = '<svg viewBox="0 0 1024 1024"><text>SVG</text></svg>'
        self.assertEqual(finalize_svg('SVG:\n' + svg), (svg, False))

    def test_rejects_conflicting_attributes(self):
        svg = '<svg><marker viewBox="0 0 24 16" viewBox="0 0 12 8"/></svg>'
        with self.assertRaisesRegex(ElementTree.ParseError, 'duplicate attribute'):
            finalize_svg(svg)

    def test_preserves_tag_like_content_and_attribute_values(self):
        apparent_tag = '<marker viewBox="first" viewBox="first"/>'
        content = f'<!-- {apparent_tag} --><![CDATA[{apparent_tag}]]><?note {apparent_tag}?>'
        before = """<marker id="marker > point" data-note='viewBox="first"'"""
        duplicate = '\n viewBox = "first"'
        single = " viewBox='first'"
        raw_svg = f'<svg>{content}{before}{single}{duplicate}/></svg>'
        expected = f'<svg>{content}{before}{single}/></svg>'
        self.assertEqual(finalize_svg(raw_svg), (expected, True))

    def test_other_malformed_xml_still_fails(self):
        for svg in ('<svg><path></svg>', '<svg id="x" id="x"><path></svg>'):
            with self.subTest(svg=svg), self.assertRaises(ElementTree.ParseError):
                finalize_svg(svg)

    def test_incomplete_svg_keeps_its_own_error(self):
        with self.assertRaises(IncompleteSVGError):
            finalize_svg('<svg><path/>')


if __name__ == '__main__':
    unittest.main()
