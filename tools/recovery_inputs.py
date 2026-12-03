"""Align a flowchart raster and predicted SVG for measuring missing ink.

All arrays and node geometry use pixel coordinates in the analysis canvas.
The SVG root viewBox supplies the coordinate frame for writing repaired paths.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps
from resvg_py import svg_to_bytes
import svgelements as se


@dataclass
class Node:
    label: str
    bbox: tuple
    contour: np.ndarray
    uid: str = ""

    @property
    def center(self):
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2, (y0 + y1) / 2)


@dataclass
class Inputs:
    original_rgb: np.ndarray
    predicted_rgb: np.ndarray
    ink: np.ndarray
    predicted_ink: np.ndarray
    node_mask: np.ndarray
    nodes: list[Node]
    scale: float
    origin: tuple
    registration_shift_px: tuple
    predicted_shafts: list[np.ndarray]
    text_mask: np.ndarray | None = None

    def to_svg(self, point):
        return (point[0] / self.scale + self.origin[0],
                point[1] / self.scale + self.origin[1])


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]


def _viewport(root):
    if "viewBox" in root.attrib:
        return tuple(map(float, re.split(r"[\s,]+", root.attrib["viewBox"].strip())))
    return (0, 0, float(root.attrib["width"].removesuffix("px")),
            float(root.attrib["height"].removesuffix("px")))


def _raster(root, width, height):
    # Normalize the viewport, including Graphviz exports that specify size in pt.
    root.set("width", str(width))
    root.set("height", str(height))
    png = svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"),
                       background="#ffffff")
    with Image.open(BytesIO(png)) as image:
        return np.asarray(image.convert("RGB"))


def _ink(rgb, scale):
    radius = max(1, round(2 * scale))
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
    background = cv2.dilate(rgb, kernel)
    contrast = cv2.subtract(background, rgb).max(axis=2)
    return (contrast >= 23) | (rgb.max(axis=2) < 100)


def _shift_if_supported(ink, prediction):
    # Estimate only translation. Accept it only when the input-to-prediction ink
    # overlap independently improves; edits to an individual arrow are not a warp.
    h, w = ink.shape
    reduction = min(1.0, 600 / max(w, h))
    size = (max(1, round(w * reduction)), max(1, round(h * reduction)))
    if min(size) < 8:
        return (0, 0)
    a, b = [cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA)
            for x in (ink, prediction)]
    a, b = (cv2.GaussianBlur(x, (3, 3), 0.7) for x in (a, b))
    shift, response = cv2.phaseCorrelate(a, b)
    if response < 0.1 or not all(math.isfinite(v) for v in shift):
        return (0, 0)
    dx, dy = (round(v) for v in shift)
    if (dx, dy) == (0, 0) or max(abs(dx), abs(dy)) > 0.02 * min(size):
        return (0, 0)
    moved = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), size)
    norm = max(1e-6, np.linalg.norm(a) * np.linalg.norm(b))
    gain = (np.sum(moved * b) - np.sum(a * b)) / norm
    return (round(dx / reduction), round(dy / reduction)) if gain > 0.04 else (0, 0)


_SHAPES = {"path", "rect", "circle", "ellipse", "polygon"}


def _shape_path(el):
    name = _tag(el)
    if name == "path":
        d = el.get("d", "")
        try:
            return se.Path(d)
        except ValueError:
            # Follow SVG error-handling: keep valid prefix before a dangling/truncated coordinate.
            tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)
            while tokens:
                tokens.pop()
                try:
                    return se.Path(" ".join(tokens))
                except ValueError:
                    continue
            return se.Path()
    cls = {"rect": se.Rect, "circle": se.Circle, "ellipse": se.Ellipse,
           "polygon": se.Polygon, "polyline": se.Polyline, "line": se.Line}[name]
    if name == "line":
        return se.Path(f"M{el.get('x1', '0')} {el.get('y1', '0')} "
                       f"L{el.get('x2', '0')} {el.get('y2', '0')}")
    try:
        return se.Path(cls({k: v for k, v in el.attrib.items() if k != "transform"}))
    except ValueError:
        return se.Path()


def _sample(path, matrix):
    path *= matrix
    path.reify()
    points = []
    for seg in path:
        if isinstance(seg, se.Move):
            if points:  # Compound glyphs and shapes are unsuitable node outlines.
                return None
            if seg.end is None or seg.end.x is None or seg.end.y is None:
                return None
            points.append((seg.end.x, seg.end.y))
        else:
            try:
                steps = max(1, math.ceil(seg.length() / 5))
                for i in range(1, steps + 1):
                    p = seg.point(i / steps)
                    if p is None or p.x is None or p.y is None:
                        return None
                    points.append((p.x, p.y))
            except (TypeError, ValueError):
                return None
    if len(points) < 2:
        return None
    arr = np.asarray(points, dtype=np.float32)
    return arr if np.isfinite(arr).all() else None


def _layout(root, scale, origin):
    outlines, labels, shafts = [], [], []
    native_edges = {}
    markers = {el.get("id") for el in root.iter() if _tag(el) == "marker"}

    def has_marker(style, key):
        value = style.get(key, style.get("marker", ""))
        match = re.fullmatch(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""", value.strip())
        return match is not None and match[1] in markers

    def visit(el, matrix, style, edge_group=None):
        name = _tag(el)
        if name in {"defs", "marker", "clipPath", "mask", "symbol"}:
            return
        inherited = dict(style)
        inherited.update(el.attrib)
        for declaration in el.get("style", "").split(";"):
            if ":" in declaration:
                key, value = declaration.split(":", 1)
                inherited[key.strip()] = value.strip()
        if inherited.get("display") == "none" or inherited.get("visibility") == "hidden":
            return
        if "transform" in el.attrib:
            matrix = se.Matrix(el.attrib["transform"]) @ matrix
        if name == "g" and "edge" in el.get("class", "").split():
            edge_group = ([], [])
            native_edges[el] = edge_group
        if name in _SHAPES | {"line", "polyline"}:
            path = _shape_path(el)
            if path and isinstance(path[-1], se.Close):
                contour = _sample(path, matrix)
                if contour is None:
                    return
                if edge_group is not None:
                    edge_group[1].append(contour)
                    return
                area = cv2.contourArea(contour)
                if area > scale**2:
                    outlines.append((area, contour))
            elif path:
                start = has_marker(inherited, "marker-start")
                end = has_marker(inherited, "marker-end")
                if start or end or edge_group is not None:
                    points = _sample(path, matrix)
                    if points is not None:
                        if end:
                            shafts.append(points)
                        if start:
                            shafts.append(points[::-1])
                        if edge_group is not None and not (start or end):
                            edge_group[0].append(points)
        elif name == "text":
            value = "".join(el.itertext()).strip()
            if value:
                point = matrix.point_in_matrix_space(se.Point(float(el.get("x", 0)), float(el.get("y", 0))))
                font = se.Length(inherited.get("font-size", "16")).value(relative_length=16)
                font = float(font or 16) * math.hypot(matrix.c, matrix.d)
                anchor = inherited.get("text-anchor", "start")
                # A point just inside the text run avoids guessing the font width.
                inset = {"end": -0.3, "middle": 0}.get(anchor, 0.3)
                labels.append((value, (point.x + inset * font, point.y - font * 0.3), font))
        for child in el:
            visit(child, matrix, inherited, edge_group)

    visit(root, se.Matrix(scale, 0, 0, scale, -origin[0]*scale, -origin[1]*scale), {})
    for lines, heads in native_edges.values():
        for line in lines:
            directions = set()
            for polygon in heads:
                # Graphviz draws the head as a separate polygon near a shaft end.
                lo, hi = polygon.min(axis=0), polygon.max(axis=0)
                center = (lo + hi) / 2
                ends = np.linalg.norm(line[[0, -1]] - center, axis=1)
                if ends.min() <= np.linalg.norm(hi - lo) + scale:
                    directions.add(int(ends.argmin()))
            shafts.extend(line if direction else line[::-1] for direction in sorted(directions))
    outlines.sort(key=lambda pair: pair[0])
    # Associate visible text with its smallest enclosing compact closed shape.
    # A long cluster border containing several nodes must not become a node.
    buckets = {}
    for label, anchor, font in labels:
        for idx, (_, contour) in enumerate(outlines):
            if cv2.pointPolygonTest(contour, anchor, False) >= 0:
                x, y, w, h = cv2.boundingRect(contour)
                if h <= 5 * font and w <= max(7, 1.9 * len(label) + 3) * font:
                    buckets.setdefault(idx, []).append(label)
                    break
    nodes = []
    for idx, words in buckets.items():
        contour = outlines[idx][1]
        a = contour.min(axis=0)
        b = contour.max(axis=0)
        nodes.append(Node(" ".join(dict.fromkeys(words)), (float(a[0]), float(a[1]),
                          float(b[0]), float(b[1])), contour, uid=f"node-{idx}"))
    return nodes, shafts


def load_inputs(png: Path, svg: Path, scale=2) -> Inputs:
    """Read a raster and SVG; fit the image to the SVG canvas preserving aspect."""
    root = ET.parse(svg).getroot()
    x0, y0, w, h = _viewport(root)
    if not all(math.isfinite(v) for v in (x0, y0, w, h, scale)) or min(w, h, scale) <= 0:
        raise ValueError("Expected a finite, positive SVG canvas and raster scale")
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    if "viewBox" not in root.attrib:
        root.set("viewBox", f"{x0} {y0} {w} {h}")
    pred = _raster(root, width, height)
    with Image.open(png) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        original = np.asarray(ImageOps.pad(white, (width, height), method=Image.Resampling.BICUBIC,
                                           color="white"))
    ink, predicted_ink = _ink(original, scale), _ink(pred, scale)
    shift = _shift_if_supported(ink, predicted_ink)
    if shift != (0, 0):
        original = cv2.warpAffine(original, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
                                  (width, height), borderValue=(255, 255, 255))
        ink = _ink(original, scale)
    nodes, shafts = _layout(root, scale, (x0, y0))
    text = deepcopy(root)
    for parent in text.iter():
        for el in list(parent):
            if _tag(el) in _SHAPES | {"line", "polyline", "image", "use"}:
                parent.remove(el)
    mask = (_raster(text, width, height).min(axis=2) < 230).astype(np.uint8)
    text_mask = mask.astype(bool)
    for node in nodes:
        cv2.fillPoly(mask, [np.rint(node.contour).astype(np.int32)], 1)
    return Inputs(original, pred, ink, predicted_ink, mask.astype(bool),
                  nodes, scale, (x0, y0), shift, shafts, text_mask)
