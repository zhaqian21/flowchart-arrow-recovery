"""Associate competing SVG shafts with coherent, native-image dash chains."""
import math

import numpy as np

from recovery_guards import match_port
from recovery_trace import _link_dashes, _chains


def project(points, path):
    """Distance, tangent and arclength of the closest polyline projection."""
    path = np.asarray(path, dtype=float)
    starts, delta = path[:-1], np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    keep = lengths > 1e-8
    starts, delta, lengths = starts[keep], delta[keep], lengths[keep]
    if not len(lengths):
        return None
    offset = np.asarray(points)[:, None] - starts[None]
    t = np.clip(np.einsum('ijk,jk->ij', offset, delta) / lengths**2, 0, 1)
    distance = np.linalg.norm(offset - t[:, :, None] * delta, axis=2)
    nearest = distance.argmin(axis=1)
    index = np.arange(len(points))
    along = np.r_[0, lengths.cumsum()][nearest] + t[index, nearest] * lengths[nearest]
    return distance[index, nearest], delta[nearest] / lengths[nearest, None], along


def samples(path, count=64):
    path = np.asarray(path, dtype=float)
    length = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    stops = np.linspace(0, length[-1], count)
    return np.column_stack([np.interp(stops, length, axis) for axis in path.T])


class StrokeOwnership:
    def __init__(self, dashes, inputs):
        self.inputs = inputs
        self.tracks = []
        # Use observed reciprocal chains before any inferred gap bridges. The
        # same stable dash IDs are shared by existing and proposed SVG paths.
        for ids in _chains(_link_dashes(dashes)) if dashes else ():
            if len(ids) < 4:
                continue
            points = np.array([dashes[i].center for i in ids])
            self.tracks.append(dict(ids=ids, points=points,
                                    end_lengths=(dashes[ids[0]].length, dashes[ids[-1]].length),
                                    width=float(np.median([dashes[i].width for i in ids]))))

    def visible(self, path):
        points = samples(path)
        xy = np.rint(points).astype(int)
        h, w = self.inputs.node_mask.shape
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        inside = np.ones(len(points), bool)
        inside[valid] = self.inputs.node_mask[xy[valid, 1], xy[valid, 0]]
        return points[~inside]

    def associate(self, path, reach, width, allowed_ids=None):
        visible = self.visible(path)
        if len(visible) < 4:
            return None, []
        path_projection = project(visible, path)
        if path_projection is None:
            return None, []
        options = []
        for index, track in enumerate(self.tracks):
            if allowed_ids is not None and not set(track['ids']).issubset(allowed_ids):
                continue
            points = track['points']
            if np.any(points.max(axis=0) < visible.min(axis=0) - reach) or np.any(
                    points.min(axis=0) > visible.max(axis=0) + reach):
                continue
            distance, tangent, along = project(visible, points)
            length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            before = (along <= 1e-8) & (np.einsum('ij,ij->i', visible - points[0], tangent)
                                       < -.5 * track['end_lengths'][0])
            after = (along >= length - 1e-8) & (np.einsum('ij,ij->i', visible - points[-1], tangent)
                                                > .5 * track['end_lengths'][1])
            agreement = np.abs(np.einsum('ij,ij->i', tangent, path_projection[1]))
            supported = (distance <= reach) & (agreement >= .85) & ~before & ~after
            coverage = float(supported.mean())
            if coverage < .6:
                continue
            score = float(np.median(distance))
            options.append(dict(track=index, distance=round(score, 4), coverage=round(coverage, 4),
                                dash_ids=track['ids']))
        options.sort(key=lambda o: o['distance'])
        if not options or (len(options) > 1 and options[1]['distance'] - options[0]['distance'] <= width):
            return None, options[:2]
        return options[0]['track'], options[:2]

    def independent(self, first, second, path):
        a, b = self.tracks[first], self.tracks[second]
        if set(a['ids']) & set(b['ids']):
            return False
        pa, pb = project(a['points'], path), project(b['points'], path)
        lo = max(pa[2].min(), pb[2].min())
        hi = min(pa[2].max(), pb[2].max())
        shorter = min(np.ptp(pa[2]), np.ptp(pb[2]))
        if shorter <= 0 or hi - lo < .5 * shorter:
            return False
        ap = a['points'][(pa[2] >= lo) & (pa[2] <= hi)]
        bp = b['points'][(pb[2] >= lo) & (pb[2] <= hi)]
        if min(len(ap), len(bp)) < 3:
            return False
        separation = min(np.median(project(ap, b['points'])[0]), np.median(project(bp, a['points'])[0]))
        return bool(separation > 2 * max(a['width'], b['width']))

    def decide(self, arrow, route, shafts):
        inputs = self.inputs
        proposed = np.asarray(arrow.points, dtype=float)
        pair = [match_port(p, inputs.nodes, inputs.scale, route.stroke_width)
                for p in (proposed, proposed[::-1])]
        result = dict(status='unrelated', pair=pair, comparisons=[])
        if None in pair or pair[0] == pair[1]:
            return result
        nodes = [inputs.nodes[i] for i in pair]
        size = min(math.sqrt((n.bbox[2]-n.bbox[0])*(n.bbox[3]-n.bbox[1])) for n in nodes)
        reach = max(4 * inputs.scale, 3 * route.stroke_width, .25 * size)
        proposed_visible = self.visible(proposed)
        if len(proposed_visible) < 4:
            return result
        # Generated paths already have observed identities and tight geometry;
        # only the existing SVG needs a broad layout-drift search corridor.
        own_ids = set(getattr(route, 'dash_ids', ()))
        first, first_options = self.associate(proposed, min(reach, max(inputs.scale, 2 * route.stroke_width)),
                                             route.stroke_width, allowed_ids=own_ids)
        for index, shaft in enumerate(shafts):
            shaft = np.asarray(shaft, dtype=float)
            if len(shaft) < 2:
                continue
            other_pair = [match_port(p, inputs.nodes, inputs.scale, route.stroke_width)
                          for p in (shaft, shaft[::-1])]
            if other_pair != pair:
                continue
            proximity = project(proposed_visible, shaft)
            if proximity is None or np.median(proximity[0]) > reach:
                continue
            other_visible = self.visible(shaft)
            if len(other_visible) < 4:
                # A matching node pair hidden by masks cannot establish a
                # shared or separate shaft. Keep it explicitly unresolved.
                status, second_options = 'uncertain', []
            else:
                separation = max(np.median(proximity[0]),
                                 np.median(project(other_visible, proposed)[0]))
                if separation > reach:
                    continue
                second, second_options = self.associate(shaft, reach, route.stroke_width)
                if first is None or second is None:
                    status = 'uncertain'
                elif first == second:
                    status = 'duplicate'
                elif self.independent(first, second, proposed):
                    status = 'parallel'
                else:
                    status = 'uncertain'
            result['comparisons'].append(dict(existing_shaft=index, status=status,
                                               proposed_tracks=first_options, existing_tracks=second_options))
            if status == 'duplicate':
                result['status'] = status
                return result
        decisions = [r['status'] for r in result['comparisons']]
        result['status'] = 'uncertain' if 'uncertain' in decisions else ('parallel' if decisions else 'unrelated')
        return result
