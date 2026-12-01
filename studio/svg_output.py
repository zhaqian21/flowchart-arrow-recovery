"""Validate completed SVG output and repair identical duplicate attributes."""

import re
from xml.etree import ElementTree
from xml.parsers.expat import errors


class IncompleteSVGError(ValueError):
    """Generation ended before a complete SVG element was available."""


_SVG = re.compile(r'<svg\b.*?</svg>', re.DOTALL)
_ATTRIBUTE = re.compile(
    r"""\s+(?P<name>[^\s<>=/"']+)\s*=\s*(?P<value>"[^"]*"|'[^']*')"""
)
# Match whole tags so attribute values stay intact. Consume other markup that
# can contain tag-shaped text without rewriting its contents.
_MARKUP = re.compile(
    r'<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>'
    rf"""|<[^\s<>/!?="']+(?P<attributes>(?:{_ATTRIBUTE.pattern})+)\s*/?>""",
    re.DOTALL,
)
_DUPLICATE_ATTRIBUTE = errors.codes[errors.XML_ERROR_DUPLICATE_ATTRIBUTE]


def _deduplicate_tag(match):
    attributes = match['attributes']
    if attributes is None:
        return match.group()

    values = {}

    def keep_attribute(attribute):
        name = attribute['name']
        value = attribute['value'][1:-1]
        if name in values and values[name] == value:
            return ''
        # Preserve conflicting duplicates for the XML parser to reject.
        values.setdefault(name, value)
        return attribute.group()

    start, end = match.span('attributes')
    tag = match.group()
    return (
        tag[:start - match.start()]
        + _ATTRIBUTE.sub(keep_attribute, attributes)
        + tag[end - match.start():]
    )


def finalize_svg(raw):
    """Return the validated SVG and whether it required a repair."""
    match = _SVG.search(raw)
    if match is None:
        raise IncompleteSVGError('The model returned an incomplete SVG')
    svg = match.group()
    was_repaired = False
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        if exc.code != _DUPLICATE_ATTRIBUTE:
            raise
        svg = _MARKUP.sub(_deduplicate_tag, svg)
        root = ElementTree.fromstring(svg)
        was_repaired = True
    if root.tag.rsplit('}', 1)[-1] != 'svg':
        raise ValueError('Invalid SVG root')
    return svg, was_repaired
