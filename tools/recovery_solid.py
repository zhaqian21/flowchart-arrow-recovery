"""Extract unexplained solid arrow shafts and resolve crossings via tangent+color pairing.

Extends dashed-only recovery to solid arrows (and solid+dashed crossings):
  1. Computes residual non-node ink not explained by predicted SVG strokes;
  2. Skeletonizes residual strokes (pure OpenCV/NumPy Zhang-Suen thinning);
  3. Splits skeleton at junction/crossing pixels (degree >= 3) into clean branches;
  4. Pairs incoming/outgoing branches across every crossing by collinearity and color;
  5. Emits Route-compatible solid candidates for unified orientation & deduplication.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class SolidRoute:
    points: np.ndarray
    dash_count: int
    dash_length: float
    pitch: float
    stroke_width: float
    novel_fraction: float
    color: tuple | None
    dash_ids: tuple = field(default_factory=tuple)
    is_solid: bool = True


def _zhang_suen_thin(binary: np.ndarray, max_iter: int = 16) -> np.ndarray:
    """Fast vectorized Zhang-Suen skeletonization cropped to the active bounding box."""
    ys, xs = np.nonzero(binary)
    if len(ys) == 0:
        return np.zeros_like(binary, dtype=np.uint8)
    y0, y1 = max(0, int(ys.min()) - 1), min(binary.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(binary.shape[1], int(xs.max()) + 2)
    img = (binary[y0:y1, x0:x1] > 0).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0
            remove = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond3 & cond4
            if remove.any():
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break
    out = np.zeros_like(binary, dtype=np.uint8)
    out[y0:y1, x0:x1] = img
    return out


def _trace_skeleton_branches(skel: np.ndarray) -> list[np.ndarray]:
    """Trace 8-connected skeleton pixels into non-branching polylines, splitting at junctions."""
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return []

    # Compute 8-neighbor degree for each foreground pixel
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
    junction_mask = (skel > 0) & (deg >= 3)
    # Remove junction pixels temporarily so remaining components are pure 1D chains
    chains_img = ((skel > 0) & (~junction_mask)).astype(np.uint8)

    visited = np.zeros_like(chains_img, dtype=bool)
    branches = []

    def neighbors8(y, x):
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and chains_img[ny, nx]:
                    out.append((ny, nx))
        return out

    # Start from degree-1 endpoints first, then any remaining closed/loop pixels
    c_deg = cv2.filter2D(chains_img, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
    starts = list(zip(*np.nonzero((chains_img > 0) & (c_deg <= 1))))
    starts.extend(list(zip(*np.nonzero((chains_img > 0) & (c_deg > 1)))))

    for sy, sx in starts:
        if visited[sy, sx]:
            continue
        pts = [(sx, sy)]
        visited[sy, sx] = True
        cy, cx = sy, sx
        while True:
            nxt = [p for p in neighbors8(cy, cx) if not visited[p[0], p[1]]]
            if not nxt:
                break
            # Prefer straightest step if multiple neighbors
            ny, nx = nxt[0]
            visited[ny, nx] = True
            pts.append((nx, ny))
            cy, cx = ny, nx
        if len(pts) >= 5:
            branches.append(np.asarray(pts, dtype=float))
    return branches


def _endpoint_tangent(pts: np.ndarray, at_start: bool, span: float = 10.0) -> np.ndarray:
    """Outward unit tangent at start (index 0) or end (index -1) of a polyline."""
    seq = pts if at_start else pts[::-1]
    d = np.linalg.norm(np.diff(seq, axis=0), axis=1).cumsum()
    idx = min(1 + int(np.searchsorted(d, span)), len(seq) - 1)
    delta = seq[0] - seq[idx]
    return delta / max(float(np.linalg.norm(delta)), 1e-8)


def _branch_color(pts: np.ndarray, rgb: np.ndarray | None) -> np.ndarray | None:
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    idx = np.linspace(0, len(pts) - 1, min(len(pts), 24)).astype(int)
    cols = []
    for x, y in np.rint(pts[idx]).astype(int):
        if 0 <= x < w and 0 <= y < h:
            c = rgb[y, x]
            if int(c.min()) < 225:
                cols.append(c)
    if not cols:
        return None
    return np.median(cols, axis=0).astype(float)


def _pair_branches_across_crossings(
    branches: list[np.ndarray],
    rgb: np.ndarray | None,
    max_gap: float,
    cos_threshold: float = 0.82,
    color_tol: float = 48.0,
    max_branches: int = 120,
) -> list[np.ndarray]:
    """Greedily stitch collinear, color-consistent branches across crossings/junctions."""
    if len(branches) <= 1:
        return branches
    if len(branches) > max_branches:
        branches = sorted(branches, key=len, reverse=True)[:max_branches]

    active = [b.copy() for b in branches]
    colors = [_branch_color(b, rgb) for b in active]
    tangs = [(_endpoint_tangent(b, True), _endpoint_tangent(b, False)) for b in active]

    merged = True
    while merged:
        merged = False
        best_pair = None
        best_cost = float("inf")
        n = len(active)
        for i in range(n):
            bi = active[i]
            if bi is None:
                continue
            ci = colors[i]
            pi0, pi1 = bi[0], bi[-1]
            ti0, ti1 = tangs[i]
            for j in range(i + 1, n):
                bj = active[j]
                if bj is None:
                    continue
                cj = colors[j]
                if ci is not None and cj is not None:
                    if float(np.max(np.abs(ci - cj))) > color_tol:
                        continue
                pj0, pj1 = bj[0], bj[-1]
                tj0, tj1 = tangs[j]
                for end_i, pi, ti in ((0, pi0, ti0), (1, pi1, ti1)):
                    for end_j, pj, tj in ((0, pj0, tj0), (1, pj1, tj1)):
                        dx = pj[0] - pi[0]
                        if abs(dx) > max_gap:
                            continue
                        dy = pj[1] - pi[1]
                        if abs(dy) > max_gap:
                            continue
                        gap = math.hypot(dx, dy)
                        if gap > max_gap:
                            continue
                        align = -(ti[0] * tj[0] + ti[1] * tj[1])
                        if align < cos_threshold:
                            continue
                        if gap > 2.0:
                            bx, by = dx / gap, dy / gap
                            if (ti[0] * bx + ti[1] * by) < cos_threshold or (-tj[0] * bx - tj[1] * by) < cos_threshold:
                                continue
                        cost = gap + 15.0 * (1.0 - align)
                        if cost < best_cost:
                            best_cost = cost
                            best_pair = (i, end_i, j, end_j)
        if best_pair is not None:
            i, end_i, j, end_j = best_pair
            bi = active[i][::-1] if end_i == 0 else active[i]
            bj = active[j] if end_j == 0 else active[j][::-1]
            active[i] = np.vstack([bi, bj])
            colors[i] = _branch_color(active[i], rgb)
            tangs[i] = (_endpoint_tangent(active[i], True), _endpoint_tangent(active[i], False))
            active[j] = None
            merged = True

    return [b for b in active if b is not None]


def _simplify_polyline(pts: np.ndarray, epsilon: float = 1.5) -> np.ndarray:
    approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), epsilon, False)
    out = approx.reshape(-1, 2).astype(float)
    return out if len(out) >= 2 else pts[[0, -1]]


def propose_solid_routes(
    ink: np.ndarray,
    predicted_ink: np.ndarray,
    node_mask: np.ndarray,
    *,
    rgb: np.ndarray | None = None,
    scale: float = 2.0,
    min_length_px: float | None = None,
) -> list[SolidRoute]:
    """Extract unexplained solid arrow routes and stitch them across crossings."""
    # Dilate predicted_ink generously to suppress layout-drifted copies of already-drawn solid edges
    dil_k = max(5, int(round(4.0 * scale)) | 1)
    explained = cv2.dilate(predicted_ink.astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)) > 0
    residual = (ink & (~explained) & (~node_mask)).astype(np.uint8)

    # Remove tiny isolated specks and short dashes (keep connected solid segments)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    clean = np.zeros_like(residual)
    min_area = max(18, int(round(10.0 * (scale ** 2))))
    for comp in range(1, num):
        area = int(stats[comp, cv2.CC_STAT_AREA])
        bw = int(stats[comp, cv2.CC_STAT_WIDTH])
        bh = int(stats[comp, cv2.CC_STAT_HEIGHT])
        if area < min_area or max(bw, bh) < max(10, int(round(6.0 * scale))):
            continue
        # Reject filled solid blobs (boxes/icons); solid line strokes have low fill ratio or thin span
        if min(bw, bh) > 12 * scale and area / max(bw * bh, 1) > 0.45:
            continue
        clean[labels == comp] = 1

    if not clean.any():
        return []

    # Estimate local stroke width via distance transform on residual mask
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 3)
    skel = _zhang_suen_thin(clean)
    branches = _trace_skeleton_branches(skel)
    if not branches:
        return []

    max_gap = max(14.0 * scale, 20.0)
    stitched = _pair_branches_across_crossings(branches, rgb, max_gap=max_gap)

    min_len = min_length_px if min_length_px is not None else max(18.0 * scale, 24.0)
    routes = []
    for pts in stitched:
        arc = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if arc < min_len:
            continue
        # Reject closed loops (e.g. an unmasked box outline)
        if float(np.linalg.norm(pts[0] - pts[-1])) < max(8.0 * scale, 0.15 * arc):
            continue
        # Measure stroke width along the middle 60% of the shaft so wide arrowheads
        # at the ends do not inflate the width estimate; subtract 1.5 for distanceTransform's
        # 1-based center offset + antialiasing halo.
        m0, m1 = len(pts) // 5, max(len(pts) // 5 + 1, len(pts) - len(pts) // 5)
        mid = pts[m0:m1] if len(pts) >= 5 else pts
        xs = np.clip(np.rint(mid[:, 0]).astype(int), 0, dist.shape[1] - 1)
        ys = np.clip(np.rint(mid[:, 1]).astype(int), 0, dist.shape[0] - 1)
        dvals = dist[ys, xs]
        widths = np.maximum(1.0, 1.5 * dvals - 0.5)
        sw = float(np.clip(np.median(widths[dvals > 0]) if (dvals > 0).any() else scale, 1.0, 6.0 * scale))
        col = _branch_color(pts, rgb)
        col_tuple = tuple(float(c) for c in col) if col is not None else None
        simp = _simplify_polyline(pts, epsilon=max(1.2, 0.6 * scale))
        # Set synthetic dash_length / pitch proportional to stroke width so downstream
        # reach & dedup tolerances scale consistently with dashed routes.
        pseudo_dash = max(4.0 * sw, 3.0 * scale)
        routes.append(SolidRoute(
            points=simp,
            dash_count=max(2, int(round(arc / pseudo_dash))),
            dash_length=pseudo_dash,
            pitch=1.8 * pseudo_dash,
            stroke_width=sw,
            novel_fraction=1.0,
            color=col_tuple,
            dash_ids=(),
            is_solid=True,
        ))
    return routes
