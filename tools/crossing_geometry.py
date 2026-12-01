"""Find transverse interior intersections between Graphviz edge centerlines.

Coordinates and tolerances are in the same SVG user coordinate system. Paths
should contain only the shaft of an edge. Arrowhead polygons, node outlines
and text are separate objects. Shared-endpoint or visible-pixel policies
belong to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Crossing:
    x: float
    y: float
    angle: float  # Smallest angle between neighboring arms, in degrees.


_TOKEN = re.compile(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2}


def _between(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _chord_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == dy == 0:
        return math.dist(p, a)
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return math.dist(p, _between(a, b, max(0.0, min(1.0, t))))


def _flatten_cubic(a, b, c, d, tolerance, result, depth=0):
    if max(_chord_distance(b, a, d), _chord_distance(c, a, d)) <= tolerance:
        result.append(d)
        return
    if depth >= 24:
        raise ValueError("Cubic cannot be flattened within the requested tolerance")
    ab, bc, cd = _between(a, b, .5), _between(b, c, .5), _between(c, d, .5)
    left, right = _between(ab, bc, .5), _between(bc, cd, .5)
    middle = _between(left, right, .5)
    _flatten_cubic(a, ab, left, middle, tolerance, result, depth + 1)
    _flatten_cubic(middle, right, cd, d, tolerance, result, depth + 1)


def flatten_svg_path(d, tolerance=0.25):
    """Flatten a single open SVG M/L/H/V/C/S/Q/T path; reject other commands."""
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if _TOKEN.sub("", d).replace(",", "").strip():
        raise ValueError("Unexpected SVG path characters")
    tokens = _TOKEN.findall(d)
    if not tokens or tokens[0].upper() != "M":
        raise ValueError("An edge path must start with M")
    i, cmd, current = 0, "", (0.0, 0.0)
    result, previous_cubic, previous_quadratic = [], None, None
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        op = cmd.upper()
        if op not in _ARITY:
            raise ValueError(f"Unsupported edge path command: {cmd}")
        size = _ARITY[op]
        args = tokens[i:i + size]
        if len(args) != size or any(a.isalpha() for a in args):
            raise ValueError(f"Incomplete edge path command: {cmd}")
        values = [float(a) for a in args]
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite edge coordinates")
        i += size
        ox, oy = current if cmd.islower() else (0.0, 0.0)
        if op == "H":
            end = (values[0] + ox, current[1])
        elif op == "V":
            end = (current[0], values[0] + oy)
        else:
            end = (values[-2] + ox, values[-1] + oy)
        cubic, quadratic = None, None
        if op == "M":
            if result:
                raise ValueError("Each edge subpath must be supplied separately")
            result.append(end)
            cmd = "l" if cmd.islower() else "L"
        elif op in ("C", "S"):
            first = ((values[0] + ox, values[1] + oy) if op == "C" else
                     _between(current, previous_cubic or current, -1))
            cubic = (values[-4] + ox, values[-3] + oy)
            _flatten_cubic(current, first, cubic, end, tolerance, result)
        elif op in ("Q", "T"):
            quadratic = ((values[0] + ox, values[1] + oy) if op == "Q" else
                         _between(current, previous_quadratic or current, -1))
            _flatten_cubic(current, _between(current, quadratic, 2 / 3),
                           _between(end, quadratic, 2 / 3), end, tolerance, result)
        else:
            result.append(end)
        current, previous_cubic, previous_quadratic = end, cubic, quadratic
    return [p for i, p in enumerate(result) if i == 0 or p != result[i - 1]]


def _segment_hits(a, b, c, d):
    """Intersection parameters, including polyline vertices, for nonparallel segments."""
    if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]) or
            max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
        return None
    ax, ay = b[0] - a[0], b[1] - a[1]
    bx, by = d[0] - c[0], d[1] - c[1]
    determinant = ax * by - ay * bx
    if abs(determinant) <= 1e-12 * math.hypot(ax, ay) * math.hypot(bx, by):
        return None
    dx, dy = c[0] - a[0], c[1] - a[1]
    t, u = (dx * by - dy * bx) / determinant, (dx * ay - dy * ax) / determinant
    if -1e-10 <= t <= 1 + 1e-10 and -1e-10 <= u <= 1 + 1e-10:
        return max(0.0, min(1.0, t)), max(0.0, min(1.0, u))
    return None


def _arms(points, segment, t):
    """Return the neighboring vertices on either side of an interior point."""
    before = segment - (t <= 1e-10)
    after = segment + 1 + (t >= 1 - 1e-10)
    if before < 0 or after >= len(points):
        return None
    return points[before], points[after]


def _alternating_angle(center, arms_a, arms_b):
    rays = sorted((math.atan2(p[1] - center[1], p[0] - center[0]), label)
                  for label, arm in enumerate((arms_a, arms_b)) for p in arm)
    gaps = []
    for i, (angle, label) in enumerate(rays):
        other, other_label = rays[(i + 1) % 4]
        if label == other_label:
            return 0.0
        gaps.append(math.degrees((other - angle) % (2 * math.pi)))
    return min(gaps)


def proper_crossings(a, b, *, min_angle=8.0, endpoint_margin=3.0):
    """Return transverse crossings of two polylines, excluding touches and overlaps.

    Four outgoing arms must alternate by input path around the crossing. The
    endpoint margin is Euclidean distance to any of the four shaft terminals.
    Reducing min_angle admits shallow crossings but increases sensitivity to
    the curve-flattening tolerance. min_angle=0 still rejects exact tangencies.
    """
    if not 0 <= min_angle <= 90 or not math.isfinite(endpoint_margin) or endpoint_margin < 0:
        raise ValueError("Expected min_angle in [0, 90] and nonnegative finite margin")
    a = [v for i, v in enumerate(a) if not i or v != a[i - 1]]
    b = [v for i, v in enumerate(b) if not i or v != b[i - 1]]
    if len(a) < 2 or len(b) < 2:
        return []
    terminals, hits = (a[0], a[-1], b[0], b[-1]), []
    for i, (p, q) in enumerate(zip(a, a[1:])):
        for j, (r, s) in enumerate(zip(b, b[1:])):
            params = _segment_hits(p, q, r, s)
            if params is None:
                continue
            t, u = params
            xy = _between(p, q, t)
            aa, ab = _arms(a, i, t), _arms(b, j, u)
            if not aa or not ab or any(math.dist(xy, end) <= endpoint_margin for end in terminals):
                continue
            angle = _alternating_angle(xy, aa, ab)
            if angle <= 1e-7 or angle + 1e-9 < min_angle:
                continue
            if all(math.hypot(xy[0] - hit.x, xy[1] - hit.y) > 1e-6 for hit in hits):
                hits.append(Crossing(xy[0], xy[1], angle))
    return hits
