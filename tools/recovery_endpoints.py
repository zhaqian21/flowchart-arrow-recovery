"""Orient raster dash chains using local arrowhead shape and node outlines.

All coordinates and lengths are in the aligned raster, in pixels. A source
requires a plausible continuation to a node. A target additionally requires
a filled triangular tip pointing along the chain toward a node boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass
class DirectedRoute:
    source: str
    target: str
    points: list
    arrow_score: float
    evidence: dict
    source_id: str | None = None
    target_id: str | None = None


def _outward(points, span):
    distances = np.linalg.norm(points[1:] - points[:-1], axis=1).cumsum()
    idx = min(1 + np.searchsorted(distances, span), len(points) - 1)
    delta = points[0] - points[idx]
    return delta / max(np.linalg.norm(delta), 1e-6)


def _closest_boundary(node, origin, direction, reach):
    """Find the first boundary along an outward ray, allowing lateral drift."""
    left, top, right, bottom = node.bbox
    if origin[0] < left - reach or origin[0] > right + reach:
        return None
    if origin[1] < top - reach or origin[1] > bottom + reach:
        return None
    outline = np.asarray(node.contour, dtype=float).reshape(-1, 2)
    if len(outline) < 3:
        return None
    # Inside a slightly displaced predicted shape, attach at the inferred tip.
    if cv2.pointPolygonTest(outline.astype('float32'), tuple(map(float, origin)), False) > 0:
        return 0., origin
    ends = np.roll(outline, -1, axis=0)
    seg = ends - outline
    # Distance to the ray is weighted more heavily than distance along it.
    normal = np.array([-direction[1], direction[0]])
    transform = np.array([direction, 3. * normal]).T
    starts_t = (outline - origin) @ transform
    seg_t = seg @ transform
    fraction = np.clip(-np.einsum('ij,ij->i', starts_t, seg_t) /
                       np.maximum(np.einsum('ij,ij->i', seg_t, seg_t), 1e-9), 0, 1)
    offset = starts_t + fraction[:, None] * seg_t
    scores = np.linalg.norm(offset, axis=1)
    scores[offset[:, 0] < -reach * .15] = np.inf
    i = np.argmin(scores)
    if scores[i] <= reach:
        return float(scores[i]), outline[i] + fraction[i] * seg[i]
    return None


def node_identity(node, index):
    """Use the SVG outline ID, or list position for legacy in-memory nodes."""
    return getattr(node, "uid", "") or f"legacy-node-{index}"


def _node_attachment(nodes, origin, direction, reach, width):
    """Return distance, display label, attachment point and stable node ID."""
    candidates = []
    for index, node in enumerate(nodes):
        hit = _closest_boundary(node, origin, direction, reach)
        if hit is not None:
            distance, point = hit
            candidates.append((distance, node.label, point, node_identity(node, index)))
    candidates.sort(key=lambda x: x[0])
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < width):
        return None
    return candidates[0]


@lru_cache(maxsize=512)
def _triangle(length, breadth, angle):
    """Return a binary template and the offset of its apex."""
    radians = np.deg2rad(angle)
    axis = np.array([np.cos(radians), np.sin(radians)])
    normal = np.array([-axis[1], axis[0]])
    vertices = np.array([[0., 0.], -length * axis + breadth/2 * normal,
                         -length * axis - breadth/2 * normal])
    margin = max(2, int(round(.22 * breadth)))
    lower = np.floor(vertices.min(axis=0)).astype(int) - margin
    upper = np.ceil(vertices.max(axis=0)).astype(int) + margin
    template = np.zeros(tuple((upper - lower + 1)[::-1]), dtype=np.uint8)
    cv2.fillConvexPoly(template, np.rint(vertices - lower).astype('int32'), 1)
    return template, -lower


def _arrow_tip(inputs, route, origin, direction):
    width = max(1.0, float(route.stroke_width))
    reach = max(6 * inputs.scale, 4 * route.dash_length)
    radius = int(np.ceil(reach + 15 * width))
    h, w = inputs.ink.shape
    x0, y0 = np.maximum([0, 0], np.floor(origin).astype(int) - radius)
    x1, y1 = np.minimum([w, h], np.ceil(origin).astype(int) + radius + 1)
    mask = inputs.ink[y0:y1, x0:x1].copy()
    if route.color is not None:
        rgb = inputs.original_rgb[y0:y1, x0:x1].astype('float32')
        # A thin antialiased shaft can be much paler than the filled head.
        # White-background antialiasing scales absorption (255 - RGB) without
        # changing its hue. Test that chromatic direction, not RGB distance.
        absorption = 255. - rgb
        shaft = 255. - np.asarray(route.color, dtype='float32')
        strength = (absorption @ shaft) / max(float(shaft @ shaft), 1.)
        tint_error = np.max(np.abs(absorption - strength[:, :, None] * shaft), axis=2)
        mask &= (strength > .5) & (tint_error <= 32)
    mask = mask.astype('uint8')
    yy, xx = np.indices(mask.shape)
    dx, dy = xx + x0 - origin[0], yy + y0 - origin[1]
    along = dx * direction[0] + dy * direction[1]
    lateral = np.abs(dx * direction[1] - dy * direction[0])
    valid = (along >= -width) & (along <= reach) & (lateral <= 2*width + .35*np.maximum(along, 0))
    # Test only shapes wider than the stroke. The template also samples the
    # background outside the flanks, rejecting solid blobs and straight shafts.
    heading = np.rad2deg(np.arctan2(direction[1], direction[0]))
    best = None
    for length in sorted(set(max(5, round(width * f)) for f in (4, 6, 8, 10, 12))):
        for aspect in (.55, .8, 1.0):
            breadth = max(4, round(length * aspect))
            if breadth < 2.7 * width:
                continue
            for turn in (-24, -12, 0, 12, 24):
                template, (ax, ay) = _triangle(length, breadth, round(heading + turn))
                th, tw = template.shape
                if th > mask.shape[0] or tw > mask.shape[1]:
                    continue
                scores = cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED)
                sh, sw = scores.shape
                scores[~valid[ay:ay+sh, ax:ax+sw]] = -1
                _, score, _, (cx, cy) = cv2.minMaxLoc(scores)
                if score >= .72 and (best is None or score > best[0]):
                    best = (score, np.array([cx+ax+x0, cy+ay+y0], dtype=float))
    return best


def _orient_template(route, inputs, points, reach):
    alternatives = []
    for oriented in (points, points[::-1]):
        target_dir = _outward(oriented[::-1], 1.5 * route.dash_length)
        if _node_attachment(inputs.nodes, oriented[-1], target_dir, reach, route.stroke_width) is None:
            continue
        source_dir = _outward(oriented, 1.5 * route.dash_length)
        source = _node_attachment(inputs.nodes, oriented[0], source_dir, reach, route.stroke_width)
        if source is None:
            continue
        arrow = _arrow_tip(inputs, route, oriented[-1], target_dir)
        if arrow is None:
            continue
        score, tip = arrow
        target = _node_attachment(inputs.nodes, tip, target_dir, max(6 * inputs.scale, 1.5 * route.dash_length),
                                  route.stroke_width)
        if target is None or source[3] == target[3]:
            continue
        traced = np.vstack([source[2], oriented, tip]).tolist()
        evidence = dict(tip_xy=tip.tolist(), source_attach_xy=source[2].tolist(),
                        tip_to_boundary_px=float(np.linalg.norm(tip-target[2])),
                        source_extension_px=float(np.linalg.norm(oriented[0]-source[2])),
                        orientation_source="template")
        alternatives.append(DirectedRoute(source[1], target[1], traced, float(score), evidence,
                                          source_id=source[3], target_id=target[3]))
    return alternatives[0] if len(alternatives) == 1 else None


def _orient_learned(route, inputs, points, reach, native_rgb, *, threshold=0.70, margin=0.30, end_margin=0.25,
                    extended_attachment=False):
    from recovery_arrowhead_net import (
        analysis_to_native_transform,
        canonical_tip_to_native,
        extract_endpoint_patch,
        load_arrowhead_net,
    )
    if extended_attachment:
        from recovery_attachment import attach_endpoint_extended

    rgb = native_rgb if native_rgb is not None else inputs.original_rgb
    factor, offset = analysis_to_native_transform(rgb.shape[:2], inputs)
    area_scale = float(np.sqrt(np.prod(factor)))
    width_native = max(1.0, float(route.stroke_width) / max(area_scale, 1e-6))
    net = load_arrowhead_net()

    is_solid = bool(getattr(route, "is_solid", False))
    eff_threshold = max(threshold, 0.80) if is_solid else threshold
    allow_native = extended_attachment and (not is_solid)

    def _attach(origin, direction, r_lim):
        if extended_attachment:
            return attach_endpoint_extended(inputs, origin, direction, r_lim, route.stroke_width,
                                            native_rgb=rgb, allow_native_fallback=allow_native)
        hit = _node_attachment(inputs.nodes, origin, direction, r_lim, route.stroke_width)
        return hit, ("svg_strict" if hit is not None else "none")

    total_len = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    backoff = min(6.0 * route.stroke_width, 0.25 * total_len) if is_solid else 0.0

    scored = []
    for oriented in (points, points[::-1]):
        target_dir = _outward(oriented[::-1], 1.5 * route.dash_length)
        source_dir = _outward(oriented, 1.5 * route.dash_length)
        source, src_mode = _attach(oriented[0], source_dir, reach)
        target_pre, tgt_mode = _attach(oriented[-1], target_dir, reach)
        query_pt = oriented[-1] - backoff * target_dir
        origin_nat = (query_pt - offset) / factor
        dir_nat = target_dir / factor
        dir_nat /= max(float(np.linalg.norm(dir_nat)), 1e-8)
        patch = extract_endpoint_patch(rgb, origin_nat, dir_nat, width_native, route_color=getattr(route, "color", None))
        probs, tip_norm = net.predict(patch)
        p_none, p_fwd, p_rev = float(probs[0]), float(probs[1]), float(probs[2])
        tip_nat = canonical_tip_to_native(tip_norm, origin_nat, dir_nat, width_native)
        tip = tip_nat * factor + offset
        scored.append((p_fwd, p_none, p_rev, oriented, source, src_mode, target_pre, tgt_mode, target_dir, tip))

    scored.sort(key=lambda item: item[0], reverse=True)
    best, other = scored[0], scored[1]
    p_fwd, p_none, p_rev, oriented, source, src_mode, target_pre, tgt_mode, target_dir, tip = best
    if source is None or target_pre is None:
        return None
    if p_fwd < eff_threshold or (p_fwd - max(p_none, p_rev)) < margin:
        return None
    if (p_fwd - other[0]) < end_margin:
        return None
    target, tip_mode = _attach(tip, target_dir, max(8 * inputs.scale, 2.5 * route.dash_length))
    if target is None:
        target, tip_mode = target_pre, tgt_mode
    if target is None or source[3] == target[3]:
        return None
    # Precision guard: never emit a route where NEITHER endpoint is grounded in a predicted SVG node.
    if src_mode == "native_node" and tip_mode == "native_node":
        return None
    traced = np.vstack([source[2], oriented, tip]).tolist()
    evidence = dict(
        tip_xy=tip.tolist(),
        source_attach_xy=source[2].tolist(),
        tip_to_boundary_px=float(np.linalg.norm(tip - target[2])),
        source_extension_px=float(np.linalg.norm(oriented[0] - source[2])),
        orientation_source="learned",
        source_attach_mode=src_mode,
        target_attach_mode=tip_mode,
        learned_probs=dict(p_none=round(p_none, 4), p_forward=round(p_fwd, 4), p_reversed=round(p_rev, 4)),
        opposite_p_forward=round(other[0], 4),
    )
    return DirectedRoute(source[1], target[1], traced, float(p_fwd), evidence,
                         source_id=source[3], target_id=target[3])


def orient_route(route, inputs, *, orientation="template", native_rgb=None, extended_attachment=False):
    """Associate an undirected candidate with two distinct nodes, or abstain."""
    if orientation not in {"template", "learned", "hybrid"}:
        raise ValueError("orientation must be template, learned, or hybrid")
    points = np.asarray(route.points, dtype=float)
    if len(points) < 2:
        return None
    reach = max(8 * inputs.scale, 4 * route.dash_length)
    if orientation == "template":
        return _orient_template(route, inputs, points, reach)
    if orientation == "hybrid":
        hit = _orient_template(route, inputs, points, reach)
        if hit is not None:
            return hit
    return _orient_learned(route, inputs, points, reach, native_rgb, extended_attachment=extended_attachment)
