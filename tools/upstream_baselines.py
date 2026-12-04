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


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    return inter / max(aw * ah + bw * bh - inter, 1)


def _detect_node_boxes(rgb: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Detect compact closed flowchart/BPMN node shapes (boxes, rounded rects, ovals, diamonds).

    Combines two classical CV cues so touching arrows and swimlane borders do not merge
    distinct nodes into one giant connected component:
      1. Enclosed light/pastel interior components bounded by dark borders;
      2. Morphologically opened non-white foreground blobs (detaches thin 1-3px arrows).
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    min_area = max(220.0, 0.00018 * w * h)
    max_area = 0.12 * w * h
    candidates = []

    def _consider_contour(cnt, expand_px: int = 0):
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            return
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 14 or max(bw, bh) / max(min(bw, bh), 1) > 8.0:
            return
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0 or (area / hull_area) < 0.72:
            return
        approx = cv2.approxPolyDP(cnt, 0.015 * cv2.arcLength(cnt, True), True).reshape(-1, 2)
        if len(approx) < 3:
            return
        if expand_px > 0:
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            sx = (bw + 2 * expand_px) / max(bw, 1.0)
            sy = (bh + 2 * expand_px) / max(bh, 1.0)
            approx = np.column_stack([cx + (approx[:, 0] - cx) * sx, cy + (approx[:, 1] - cy) * sy])
            approx[:, 0] = np.clip(approx[:, 0], 0, w - 1)
            approx[:, 1] = np.clip(approx[:, 1], 0, h - 1)
            bx = max(0, bx - expand_px)
            by = max(0, by - expand_px)
            bw = min(w - bx, bw + 2 * expand_px)
            bh = min(h - by, bh + 2 * expand_px)
        candidates.append((area, bx, by, bw, bh, approx.astype(np.float64)))

    # Cue 1: Enclosed interior regions bounded by dark strokes (immune to touching arrows!)
    border = (gray < 195).astype(np.uint8)
    # Close 1px anti-aliased hairline gaps in thin outlines
    border = cv2.dilate(border, np.ones((2, 2), np.uint8), iterations=1)
    interior = (1 - border).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        # Skip outer canvas background touching image border
        if x <= 1 or y <= 1 or (x + bw) >= w - 1 or (y + bh) >= h - 1:
            continue
        if area < min_area or area > max_area:
            continue
        if min(bw, bh) < 14 or max(bw, bh) / max(min(bw, bh), 1) > 8.0:
            continue
        comp_mask = (labels[y : y + bh, x : x + bw] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            cnt = cnt + np.array([[[x, y]]], dtype=cnt.dtype)
            _consider_contour(cnt, expand_px=2)

    # Cue 2: Morphologically opened non-white filled shapes (catches borderless pastel nodes)
    fg = ((rgb.min(axis=2) < 238) | (gray < 232)).astype(np.uint8)
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        _consider_contour(cnt, expand_px=0)

    # Deduplicate overlapping detections (prefer smaller/tighter node boxes over enclosing pools)
    candidates.sort(key=lambda c: c[0])
    kept = []
    for _, bx, by, bw, bh, approx in candidates:
        rect = (bx, by, bw, bh)
        if any(_box_iou(rect, (kbx, kby, kbw, kbh)) > 0.45 for kbx, kby, kbw, kbh, _ in kept):
            continue
        kept.append((bx, by, bw, bh, approx))
    kept.sort(key=lambda b: (b[1], b[0]))
    return kept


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
