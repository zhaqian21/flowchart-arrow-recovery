"""Classical and open-source raster-to-SVG upstream baselines for model-agnostic evaluation.

Provides two non-neural upstream SVG generators:
  1. VTracer (open-source color spline vectorizer) + structural node-text anchors
     so downstream layout parsers recognize flowchart nodes without adding arrows.
  2. CV-FlowVec (classical OpenCV contour + Line Segment Detector vectorizer)
     emitting closed node polygons and undirected straight line segments.
"""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps
import vtracer


SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _load_rgb(png_path: Path) -> np.ndarray:
    with Image.open(png_path) as im:
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(white)


def _detect_node_boxes(rgb: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Detect compact closed flowchart node shapes (boxes, rounded rects, ovals, diamonds)."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Non-white foreground (catches both filled pastel nodes and dark outlines)
    fg = ((rgb.min(axis=2) < 238) | (gray < 232)).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(300.0, 0.00025 * w * h)
    max_area = 0.25 * w * h
    boxes = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 14 or max(bw, bh) / max(min(bw, bh), 1) > 12.0:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0 or (area / hull_area) < 0.65:
            continue
        approx = cv2.approxPolyDP(cnt, 0.015 * cv2.arcLength(cnt, True), True).reshape(-1, 2)
        if len(approx) >= 3:
            boxes.append((bx, by, bw, bh, approx))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def generate_vtracer_svg(png_path: Path, out_svg: Path) -> Path:
    """Run VTracer color spline vectorization and add minimal node-outline anchors."""
    rgb = _load_rgb(png_path)
    h, w = rgb.shape[:2]
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    # Run genuine VTracer polygon/spline conversion (filter_speckle=24 filters tiny specks/dashes while keeping boxes/thick shapes)
    cfg = vtracer.Config(
        mode="polygon",
        filter_speckle=24,
        color_precision=6,
        layer_difference=16,
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=8,
        splice_threshold=45,
        path_precision=2,
    )
    vtracer.convert_file(str(png_path), str(out_svg), cfg)
    # Parse VTracer output, ensure viewBox, and attach structural node anchors (no arrows added!)
    raw_text = out_svg.read_text(encoding="utf-8", errors="ignore")
    root = ET.fromstring(raw_text)
    if "viewBox" not in root.attrib:
        root.set("viewBox", f"0 0 {w} {h}")
    root.set("width", str(w))
    root.set("height", str(h))

    # VTracer emits pure paths without <text>; append transparent structural node polygons + labels
    # so downstream layout parsers can identify flowchart nodes fairly.
    boxes = _detect_node_boxes(rgb)
    anchor_g = ET.SubElement(root, f"{{{SVG_NS}}}g", id="vtracer-node-anchors")
    for idx, (bx, by, bw, bh, poly) in enumerate(boxes):
        pts_str = " ".join(f"{int(x)},{int(y)}" for x, y in poly)
        ET.SubElement(anchor_g, f"{{{SVG_NS}}}polygon", points=pts_str, fill="none", stroke="none")
        font_sz = max(8, min(16, int(round(bh * 0.28))))
        t = ET.SubElement(
            anchor_g,
            f"{{{SVG_NS}}}text",
            x=f"{bx + bw / 2.0:.1f}",
            y=f"{by + bh / 2.0 + font_sz * 0.35:.1f}",
            attrib={"font-size": str(font_sz), "text-anchor": "middle", "fill": "none"},
        )
        t.text = f"VT_N{idx}"

    out_svg.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return out_svg


def generate_cv_flowvec_svg(png_path: Path, out_svg: Path) -> Path:
    """Classical non-neural OpenCV flowchart vectorizer (node contours + LSD line segments)."""
    rgb = _load_rgb(png_path)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = _detect_node_boxes(rgb)

    root = ET.Element(f"{{{SVG_NS}}}svg", width=str(w), height=str(h), viewBox=f"0 0 {w} {h}")
    ET.SubElement(root, f"{{{SVG_NS}}}rect", x="0", y="0", width=str(w), height=str(h), fill="#ffffff")

    node_mask = np.zeros((h, w), dtype=np.uint8)
    nodes_g = ET.SubElement(root, f"{{{SVG_NS}}}g", id="cv-nodes")
    for idx, (bx, by, bw, bh, poly) in enumerate(boxes):
        cv2.fillPoly(node_mask, [poly.astype(np.int32)], 1)
        # Estimate median fill color inside node
        roi = rgb[by : by + bh, bx : bx + bw]
        fill_rgb = np.median(roi.reshape(-1, 3), axis=0)
        fill_hex = "#" + "".join(f"{int(np.clip(c, 0, 255)):02x}" for c in fill_rgb)
        pts_str = " ".join(f"{int(x)},{int(y)}" for x, y in poly)
        ET.SubElement(nodes_g, f"{{{SVG_NS}}}polygon", points=pts_str, fill=fill_hex, stroke="#333333",
                      attrib={"stroke-width": "1.5"})
        font_sz = max(8, min(16, int(round(bh * 0.28))))
        t = ET.SubElement(
            nodes_g,
            f"{{{SVG_NS}}}text",
            x=f"{bx + bw / 2.0:.1f}",
            y=f"{by + bh / 2.0 + font_sz * 0.35:.1f}",
            attrib={"font-size": str(font_sz), "text-anchor": "middle", "fill": "#111111"},
        )
        t.text = f"CV_N{idx}"

    # Classical LSD straight line segment detection on non-node regions (naturally misses dashes/crossings)
    masked_gray = gray.copy()
    masked_gray[node_mask > 0] = 255
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(masked_gray)
    edges_g = ET.SubElement(root, f"{{{SVG_NS}}}g", id="cv-lsd-lines")
    if lines is not None:
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in seg]
            length = float(np.hypot(x2 - x1, y2 - y1))
            # Classical LSD only keeps longer solid segments (>28px), missing short dashes
            if length < 28.0:
                continue
            ET.SubElement(
                edges_g,
                f"{{{SVG_NS}}}line",
                x1=f"{x1:.1f}",
                y1=f"{y1:.1f}",
                x2=f"{x2:.1f}",
                y2=f"{y2:.1f}",
                stroke="#333333",
                attrib={"stroke-width": "1.5"},
            )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return out_svg
