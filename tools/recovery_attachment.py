"""Extended endpoint attachment with ink-guided continuation and native node fallback.

Recovers node attachments missed by strict straight-ray matching when:
  1. A traced route stops slightly short of a predicted SVG node or bends near entry;
  2. The predicted SVG omitted a node outline (or an unlabeled junction shape like M0)
     that is clearly visible in the original native PNG.
"""
from __future__ import annotations

import cv2
import numpy as np

from recovery_arrowhead_net import analysis_to_native_transform
from recovery_endpoints import _closest_boundary, _node_attachment, node_identity


def _ink_supported_gap(ink: np.ndarray, p0: np.ndarray, p1: np.ndarray, width: float) -> float:
    """Fraction of samples along segment p0->p1 that land near raster ink."""
    delta = p1 - p0
    length = float(np.linalg.norm(delta))
    if length <= max(2.0, width):
        return 1.0
    steps = max(4, int(np.ceil(length / max(1.0, 0.5 * width))))
    ts = np.linspace(0.0, 1.0, steps)
    pts = p0[None, :] + ts[:, None] * delta[None, :]
    h, w = ink.shape
    rad = max(1, int(round(1.5 * width)))
    hits = 0
    for x, y in np.rint(pts).astype(int):
        x0, x1 = max(0, x - rad), min(w, x + rad + 1)
        y0, y1 = max(0, y - rad), min(h, y + rad + 1)
        if x0 < x1 and y0 < y1 and ink[y0:y1, x0:x1].any():
            hits += 1
    return hits / steps


def _relaxed_svg_node_attachment(nodes, origin, direction, extended_reach, width, ink):
    """Search predicted SVG nodes with wider reach/lateral tolerance, gated by ink support."""
    candidates = []
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
    normal = np.array([-direction[1], direction[0]], dtype=float)

    for index, node in enumerate(nodes):
        left, top, right, bottom = node.bbox
        if (origin[0] < left - extended_reach or origin[0] > right + extended_reach or
                origin[1] < top - extended_reach or origin[1] > bottom + extended_reach):
            continue
        outline = np.asarray(node.contour, dtype=float).reshape(-1, 2)
        if len(outline) < 3:
            continue
        if cv2.pointPolygonTest(outline.astype("float32"), tuple(map(float, origin)), False) >= 0:
            candidates.append((0.0, node.label, origin.copy(), node_identity(node, index)))
            continue
        ends = np.roll(outline, -1, axis=0)
        seg = ends - outline
        # Relax lateral penalty from 3.0x to 1.8x to accommodate gentle bends near entry.
        transform = np.array([direction, 1.8 * normal]).T
        starts_t = (outline - origin) @ transform
        seg_t = seg @ transform
        fraction = np.clip(-np.einsum("ij,ij->i", starts_t, seg_t) /
                           np.maximum(np.einsum("ij,ij->i", seg_t, seg_t), 1e-9), 0.0, 1.0)
        offset = starts_t + fraction[:, None] * seg_t
        scores = np.linalg.norm(offset, axis=1)
        scores[offset[:, 0] < -extended_reach * 0.15] = np.inf
        i = int(np.argmin(scores))
        if scores[i] <= extended_reach:
            attach = outline[i] + fraction[i] * seg[i]
            # Require either close proximity or ink support along the bridged gap.
            gap = float(np.linalg.norm(attach - origin))
            if gap <= max(12.0, 4.0 * width) or _ink_supported_gap(ink, origin, attach, width) >= 0.25:
                candidates.append((float(scores[i]), node.label, attach, node_identity(node, index)))

    candidates.sort(key=lambda x: x[0])
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < max(1.0, width):
        return None
    return candidates[0]


def _native_node_attachment(native_rgb, inputs, origin_analysis, direction_analysis, extended_reach, width):
    """Fallback: detect a real closed node/junction shape in native PNG along the ray.

    Used when Unlimited-SVG omitted a node outline or unlabeled junction dot (e.g. M0)
    that is clearly present in the original PNG.
    """
    if native_rgb is None:
        return None
    factor, offset = analysis_to_native_transform(native_rgb.shape[:2], inputs)
    area_scale = float(np.sqrt(np.prod(factor)))
    orig_nat = (np.asarray(origin_analysis, dtype=float) - offset) / factor
    dir_nat = np.asarray(direction_analysis, dtype=float) / factor
    dir_nat /= max(float(np.linalg.norm(dir_nat)), 1e-8)
    reach_nat = extended_reach / max(area_scale, 1e-6)
    w_nat = max(1.0, float(width) / max(area_scale, 1e-6))

    nh, nw = native_rgb.shape[:2]
    pad = int(np.ceil(reach_nat + 24.0 * w_nat))
    x0, y0 = max(0, int(np.floor(orig_nat[0])) - pad), max(0, int(np.floor(orig_nat[1])) - pad)
    x1, y1 = min(nw, int(np.ceil(orig_nat[0])) + pad + 1), min(nh, int(np.ceil(orig_nat[1])) + pad + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    crop = native_rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # Detect both dark outlines and non-white filled node bodies
    non_white = (crop.min(axis=2) < 238) | (gray < 232)
    mask = non_white.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    local_orig = orig_nat - np.array([x0, y0], dtype=float)
    normal = np.array([-dir_nat[1], dir_nat[0]], dtype=float)
    min_area = max(36.0, 20.0 * (w_nat ** 2))

    best = None
    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Reject thin 1D line segments; keep compact shapes (boxes, ovals, junction dots)
        if min(bw, bh) < max(5.0, 3.5 * w_nat):
            continue
        if max(bw, bh) / max(min(bw, bh), 1) > 8.0:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0 or (area / hull_area) < 0.65:
            continue
        # Ensure the contour isn't the entire crop background
        if bw > 0.92 * (x1 - x0) and bh > 0.92 * (y1 - y0):
            continue
        outline = cnt.reshape(-1, 2).astype(float)
        ends = np.roll(outline, -1, axis=0)
        seg = ends - outline
        transform = np.array([dir_nat, 2.2 * normal]).T
        starts_t = (outline - local_orig) @ transform
        seg_t = seg @ transform
        frac = np.clip(-np.einsum("ij,ij->i", starts_t, seg_t) /
                       np.maximum(np.einsum("ij,ij->i", seg_t, seg_t), 1e-9), 0.0, 1.0)
        off = starts_t + frac[:, None] * seg_t
        scores = np.linalg.norm(off, axis=1)
        scores[off[:, 0] < -2.0 * w_nat] = np.inf
        i = int(np.argmin(scores))
        if scores[i] <= reach_nat:
            attach_nat = outline[i] + frac[i] * seg[i] + np.array([x0, y0], dtype=float)
            attach_analysis = attach_nat * factor + offset
            dist_analysis = float(scores[i]) * area_scale
            cx = int(round(x0 + bx + bw / 2.0))
            cy = int(round(y0 + by + bh / 2.0))
            uid = f"native-node-{cx}-{cy}"
            label = f"native_node_{cx}_{cy}"
            if best is None or dist_analysis < best[0]:
                best = (dist_analysis, label, attach_analysis, uid)
    return best


def attach_endpoint_extended(
    inputs,
    origin,
    direction,
    reach,
    width,
    *,
    native_rgb=None,
    allow_native_fallback: bool = True,
):
    """Try strict SVG attachment -> relaxed ink-gated SVG attachment -> native PNG node fallback."""
    strict = _node_attachment(inputs.nodes, origin, direction, reach, width)
    if strict is not None:
        return strict, "svg_strict"

    extended_reach = max(reach * 2.2, 24.0 * inputs.scale)
    relaxed = _relaxed_svg_node_attachment(inputs.nodes, origin, direction, extended_reach, width, inputs.ink)
    if relaxed is not None:
        return relaxed, "svg_extended"

    if allow_native_fallback and native_rgb is not None:
        native_hit = _native_node_attachment(native_rgb, inputs, origin, direction, extended_reach, width)
        if native_hit is not None:
            return native_hit, "native_node"

    return None, "none"
