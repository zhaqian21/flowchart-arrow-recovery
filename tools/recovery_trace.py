"""Find long chains of raster dashes that are poorly explained by the SVG.

Coordinates are in aligned raster pixels. A route is undirected until the
arrowhead and the two node attachments have been inspected in the source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class Route:
    points: np.ndarray
    dash_count: int
    dash_length: float
    stroke_width: float
    novel_fraction: float
    color: np.ndarray | None = None
    bridges: int = 0
    pitch: float = 0.
    dash_ids: tuple[int, ...] = ()


@dataclass
class Dash:
    center: np.ndarray
    tangent: np.ndarray
    length: float
    width: float
    color: np.ndarray | None


def _extract_dashes(ink, node_mask, rgb, stages, *, max_extent=None, tile_edges=()):
    labels, count = ndimage.label(ink & ~node_mask, np.ones((3, 3), dtype=bool))
    stages["components"] = count
    rejected = dict(size=0, area=0, principal_axis=0, length_to_width=0)
    if tile_edges:
        rejected["tile_boundary"] = 0
    stages["rejected_components"] = rejected
    dashes = []
    for label, bounds in enumerate(ndimage.find_objects(labels), 1):
        if bounds is None:
            continue
        if tile_edges and any((
            tile_edges[0] and bounds[1].start == 0,
            tile_edges[1] and bounds[0].start == 0,
            tile_edges[2] and bounds[1].stop == ink.shape[1],
            tile_edges[3] and bounds[0].stop == ink.shape[0],
        )):
            rejected["tile_boundary"] += 1
            continue
        height, width = (axis.stop - axis.start for axis in bounds)
        # A repeated dash is short relative to a diagram, but its width is a
        # property of the pen, independent of the surrounding canvas size.
        limit = max(ink.shape) / 16 if max_extent is None else max_extent
        if not 3 <= max(height, width) <= limit:
            rejected["size"] += 1
            continue
        yy, xx = np.nonzero(labels[bounds] == label)
        if len(xx) < 4:
            rejected["area"] += 1
            continue
        xx += bounds[1].start
        yy += bounds[0].start
        pixels = np.column_stack((xx, yy))
        center = pixels.mean(axis=0)
        offsets = pixels - center
        values, axes = np.linalg.eigh(offsets.T @ offsets)
        if values[1] < 3.5 * values[0]:
            rejected["principal_axis"] += 1
            continue
        tangent = axes[:, 1]
        projection = offsets @ tangent
        length = np.ptp(projection) + 1
        width = len(xx) / length
        if length < 2.3 * width:
            rejected["length_to_width"] += 1
            continue
        color = np.median(rgb[yy, xx], axis=0) if rgb is not None else None
        dashes.append(Dash(center, tangent, length, width, color))
    return dashes


def _link_dashes(dashes):
    """Match continuations at each end, retaining only reciprocal choices."""
    centers = np.array([d.center for d in dashes])
    lengths = np.array([d.length for d in dashes])
    tree = cKDTree(centers)
    best = {}
    for i, a in enumerate(dashes):
        for j in tree.query_ball_point(a.center, 5 * a.length):
            if j <= i:
                continue
            b = dashes[j]
            short, long = sorted((lengths[i], lengths[j]))
            if long > 2.3 * short:
                continue
            if a.color is not None and np.abs(a.color - b.color).max() > 70:
                continue
            offset = b.center - a.center
            distance = np.linalg.norm(offset)
            if distance < 0.55 * long or distance > 4.6 * short:
                continue
            direction = offset / distance
            first = a.tangent @ direction
            second = b.tangent @ direction
            # A short gap can hide the bend of a curved dashed arrow. For
            # longer gaps demand tighter agreement to avoid jumping lanes.
            limit = 0.86 if distance <= 2 * long else 0.95
            if min(abs(first), abs(second)) < limit:
                continue
            score = distance / short + 6 * (2 - abs(first) - abs(second))
            end_a, end_b = (i, bool(first > 0)), (j, bool(second < 0))
            for tail, head in ((end_a, end_b), (end_b, end_a)):
                if tail not in best or score < best[tail][0]:
                    best[tail] = score, head
    links = [[] for d in dashes]
    for endpoint, (_, neighbor) in best.items():
        if neighbor in best and best[neighbor][1] == endpoint:
            links[endpoint[0]].append(neighbor[0])
    return links


def _chains(links):
    visited = set()
    for seed, neighbors in enumerate(links):
        if len(neighbors) != 1 or seed in visited:
            continue
        chain = []
        i = seed
        while i not in visited:
            chain.append(i)
            visited.add(i)
            following = [n for n in links[i] if n not in visited]
            if not following:
                break
            i = following[0]
        yield chain


@dataclass
class ChainEnd:
    dash: int
    chain: int
    direction: np.ndarray
    span: float
    period: float


def _dash_cycles(curve, supported, period):
    """Require repeated interior marks *and* gaps at the endpoint pitch.

    A continuous stroke crossing both fragments can support a narrow corridor
    without belonging to this dashed arrow. Count full interior cycles sampled
    along arc length, with the observed dash centers anchoring the phase.
    """
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    intervals = int(round(length[-1] / period))
    if intervals < 3:
        return False
    pitch = length[-1] / intervals
    if abs(pitch - period) > 0.15 * period:
        return False
    # Compare equal windows around the predicted mark center and gap center.
    offsets = np.linspace(-.12, .12, 5)
    marks = np.arange(1, intervals)[:, None]

    def occupancy(phase):
        return np.interp((phase + offsets) * pitch, length, supported).mean(axis=1)

    center = occupancy(marks)
    gap = np.minimum(occupancy(marks - .5), occupancy(marks + .5))
    distinct = (center >= .6) & (center - gap >= .4)
    return np.count_nonzero(distinct) >= max(2, int(np.ceil(len(marks) / 2)))


def _continuation(a, b, ends, dashes, ink, node_mask, rgb, periodic):
    """Sample a tangent-guided corridor between two plausible chain ends."""
    u, v = ends[a], ends[b]
    d1, d2 = dashes[u.dash], dashes[v.dash]
    shift = d2.center - d1.center
    gap = np.linalg.norm(shift)
    period = min(u.period, v.period)
    if u.chain == v.chain or gap < period or gap > 12 * period:
        return None
    if not periodic and gap > .5 * (u.span * v.span)**.5:
        return None
    if max(u.period, v.period) > 1.6 * period:
        return None
    if d1.color is not None and np.abs(d1.color - d2.color).max() > 55:
        return None
    axis = shift / gap
    if min(u.direction @ axis, -v.direction @ axis) < (.80 if periodic else .91):
        return None
    width = (d1.width + d2.width) / 2
    # A monotone turn can have variable curvature: the chord lies between
    # the tangents, but need not bisect them. If both tangents point to the
    # same side of the chord, require near-collinearity. This prevents a
    # diagonal shortcut between two parallel, displaced lanes.
    mean_direction = u.direction - v.direction
    mean_direction /= np.linalg.norm(mean_direction)
    normal = np.array([-mean_direction[1], mean_direction[0]])
    chord_normal = np.array([-axis[1], axis[0]])
    turns_continuously = (u.direction @ chord_normal) * (-v.direction @ chord_normal) < 0
    lateral_limit = width if periodic else 2 * width + .02 * gap
    if not turns_continuously and abs(normal @ shift) > lateral_limit:
        return None

    t = np.linspace(0, 1, int(np.ceil(gap)) + 1)[:, None]
    p, q = d1.center, d2.center
    curve = ((2*t**3-3*t**2+1)*p + (t**3-2*t**2+t)*gap*u.direction
             + (-2*t**3+3*t**2)*q - (t**3-t**2)*gap*v.direction)
    pixels = np.rint(curve).astype(int)
    h, w = ink.shape
    pixels[:, 0] = np.clip(pixels[:, 0], 0, w-1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, h-1)
    if node_mask[pixels[:, 1], pixels[:, 0]].mean() > .15:
        return None
    side = np.gradient(curve, axis=0)[:, ::-1] * [-1., 1.]
    side /= np.maximum(np.linalg.norm(side, axis=1)[:, None], 1e-8)
    reach = int(np.ceil(width))
    offsets = np.arange(-reach, reach+1)
    samples = np.rint(curve[:, None, :] + side[:, None, :] * offsets[None, :, None]).astype(int)
    xs = np.clip(samples[:, :, 0], 0, w-1)
    ys = np.clip(samples[:, :, 1], 0, h-1)
    valid = ink[ys, xs] & ~node_mask[ys, xs]
    if rgb is not None:
        reference = (d1.color + d2.color) / 2
        valid &= np.abs(rgb[ys, xs].astype(float) - reference).max(axis=2) <= 70
    supported = valid.any(axis=1)
    if supported.mean() < .42:
        return None
    # Reject an unsupported interior even when there is plenty of ink near
    # both ends. Ordinary dash gaps and a briefly obscured crossing can pass.
    foreground = np.flatnonzero(np.r_[True, supported, True])
    if np.diff(foreground).max() - 1 > 1.7 * period:
        return None
    if periodic and not _dash_cycles(curve, supported, (u.period + v.period) / 2):
        return None
    return curve, gap / period + 4 * (1 - supported.mean())


def _bridge_chains(links, dashes, ink, node_mask, rgb, *, periodic=False):
    ends = []
    for i, chain in enumerate(_chains(links)):
        if len(chain) < 4:
            continue
        centers = np.array([dashes[j].center for j in chain])
        steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        for oriented in (chain, chain[::-1]):
            direction = dashes[oriented[0]].center - dashes[oriented[2]].center
            direction /= max(np.linalg.norm(direction), 1e-8)
            ends.append(ChainEnd(oriented[0], i, direction, steps.sum(), np.median(steps)))
    if len(ends) < 4:
        return {}
    tree = cKDTree([dashes[e.dash].center for e in ends])
    choices = [[] for e in ends]
    curves = {}
    for i, end in enumerate(ends):
        for j in tree.query_ball_point(dashes[end.dash].center, 12 * end.period):
            if j <= i:
                continue
            continuation = _continuation(i, j, ends, dashes, ink, node_mask, rgb, periodic)
            if continuation is None:
                continue
            curve, cost = continuation
            choices[i].append((cost, j))
            choices[j].append((cost, i))
            curves[i, j] = curve
    unique = {}
    for i, options in enumerate(choices):
        options.sort()
        if options and (len(options) == 1 or options[1][0] - options[0][0] > 1):
            unique[i] = options[0][1]
    bridges = {}
    for i, j in unique.items():
        if j <= i or unique.get(j) != i:
            continue
        a, b = ends[i].dash, ends[j].dash
        links[a].append(b)
        links[b].append(a)
        bridges[a, b] = curves[i, j]
        bridges[b, a] = curves[i, j][::-1]
    return bridges


def propose_routes(ink, predicted_ink, node_mask, *, rgb=None, method="v2",
                   stages=None, geometry=None, extracted_dashes=None):
    """Return undirected raster routes, ordered by unexplained traced length.

    All masks have the same shape, with True for ink or a masked node region.
    Optional uint8 RGB pixels help separate differently colored strokes. The
    chain is traced on the full input ink before judging SVG agreement, so
    crossing a retained SVG line does not permanently cut a missing arrow.
    """
    if ink.shape != predicted_ink.shape or ink.shape != node_mask.shape or ink.ndim != 2:
        raise ValueError("ink, predicted_ink and node_mask need the same 2-D shape")
    if method not in {"v1", "v2"}:
        raise ValueError("method must be v1 or v2")
    if stages is None:
        stages = {}
    stages.update(chains_before=0, chains_after=0,
                  unchained_dashes_before=0, baseline_bridges=0, periodic_bridges=0,
                  rejected_short=0, rejected_explained=0, proposed=0)
    if geometry is not None:
        geometry.update(dashes_xy=[], chains_before=[], chains_after=[], chain_results=[],
                        proposed_order=[])
    dashes = extracted_dashes
    if dashes is None:
        dashes = _extract_dashes(ink.astype(bool), node_mask.astype(bool), rgb, stages)
    stages["extracted_dashes"] = len(dashes)
    if not dashes:
        return []
    distance = ndimage.distance_transform_edt(~predicted_ink.astype(bool))
    routes = []
    links = _link_dashes(dashes)
    before = list(_chains(links))
    stages["chains_before"] = len(before)
    stages["unchained_dashes_before"] = len(dashes) - sum(map(len, before))
    bridges = _bridge_chains(links, dashes, ink, node_mask, rgb)
    stages["baseline_bridges"] = len(bridges) // 2
    if method == "v2":
        # Search remaining fragment ends after the original reciprocal matches.
        # A less restrictive span/curvature requires independent dash-phase
        # evidence throughout the missing interval.
        extra = _bridge_chains(links, dashes, ink, node_mask, rgb, periodic=True)
        bridges.update(extra)
        stages["periodic_bridges"] = len(extra) // 2
    after = list(_chains(links))
    stages["chains_after"] = len(after)
    if geometry is not None:
        geometry.update(dashes_xy=[d.center.tolist() for d in dashes],
                        chains_before=before, chains_after=after)
    for i, chain in enumerate(after):
        if len(chain) < 8:
            stages["rejected_short"] += 1
            if geometry is not None:
                geometry["chain_results"].append("short")
            continue
        ds = [dashes[i] for i in chain]
        centers = np.array([d.center for d in ds])
        length = float(np.median([d.length for d in ds]))
        width = float(np.median([d.width for d in ds]))
        ix, iy = np.rint(centers).astype(int).T
        # Permit modest displacement of an already reconstructed shaft.
        novelty = float(np.mean(distance[iy, ix] > max(length, 3 * width)))
        if novelty < 0.55:
            stages["rejected_explained"] += 1
            if geometry is not None:
                geometry["chain_results"].append("explained")
            continue
        points = []
        count = 0
        for k, dash in enumerate(ds):
            direction = centers[min(k + 1, len(ds) - 1)] - centers[max(k - 1, 0)]
            extent = 0.5 * dash.length * dash.tangent
            if extent @ direction < 0:
                extent = -extent
            points.extend((dash.center - extent, dash.center + extent))
            if k + 1 < len(ds) and (chain[k], chain[k + 1]) in bridges:
                curve = bridges[chain[k], chain[k + 1]]
                # Trim the already represented end-dash halves.
                start = 1 + int(dash.length / 2)
                stop = len(curve) - 1 - int(ds[k + 1].length / 2)
                points.extend(curve[start:stop:max(2, int(width))])
                count += 1
        color = np.median([d.color for d in ds], axis=0) if rgb is not None else None
        pitches = [np.linalg.norm(centers[k+1] - centers[k]) for k in range(len(ds)-1)
                   if (chain[k], chain[k+1]) not in bridges]
        route = Route(np.array(points), len(ds), length, width, novelty,
                      color, count, float(np.median(pitches)), tuple(chain))
        routes.append((i, route))
        if geometry is not None:
            geometry["chain_results"].append("proposed")
    stages["proposed"] = len(routes)
    routes.sort(key=lambda entry: entry[1].dash_count * entry[1].dash_length * entry[1].novel_fraction,
                reverse=True)
    if geometry is not None:
        geometry["proposed_order"] = [index for index, _ in routes]
    return [route for _, route in routes]
