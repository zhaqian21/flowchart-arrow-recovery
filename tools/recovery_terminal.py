"""Compare stopping at an uncertain frame with an observed passage through it.

This module never removes masks or reads labels.  A counterfactual route is not
evidence by itself: its *measured*, text-masked dashes must cross the disputed
frame, and an independent incoming arrowhead must not explain a real stop.
"""
import cv2
import numpy as np

from recovery_endpoints import _triangle
from recovery_inputs import _ink
from recovery_ownership import project, samples


def _completion_upper_bound(ink, masked, template):
    """Maximum binary NCC at every placement over all masked-pixel fillings.

    Binary NCC is the Matthews correlation coefficient. With the template
    fixed, correcting a false positive or a false negative cannot lower it.
    Consequently the exact maximizing completion sets each unknown pixel to
    its template value; observed pixels remain fixed. Counts are obtained by
    cross-correlation so no exponential enumeration is needed in production.
    """
    observed = (ink & ~masked).astype('float32')
    positive = template.astype('float32')
    unknown = masked.astype('float32')
    tp = np.rint(cv2.matchTemplate(observed, positive, cv2.TM_CCORR)
                 + cv2.matchTemplate(unknown, positive, cv2.TM_CCORR))
    fp = np.rint(cv2.matchTemplate(observed, 1.-positive, cv2.TM_CCORR))
    size, positives = template.size, float(template.sum())
    negatives = size-positives
    # Rounding restores integer counts after OpenCV's float FFT arithmetic.
    tp, fp = np.clip(tp, 0, positives), np.clip(fp, 0, negatives)
    denominator = np.sqrt(positives*negatives*(tp+fp)*(size-tp-fp))
    return np.divide(tp*negatives-fp*positives, denominator,
                     out=np.zeros_like(tp), where=denominator > 0)


def _entry_exit(node, path, scale):
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    count = max(2, int(np.ceil(length / max(.5, .5 * scale))) + 1)
    points = samples(path, count)
    inside = np.array([cv2.pointPolygonTest(node.contour, tuple(map(float, p)), False) >= 0
                       for p in points])
    indices = np.flatnonzero(inside)
    if not len(indices) or indices[0] == 0 or indices[-1] == len(points)-1:
        return None
    # Crossing the frame more than once is not the local pass-through hypothesis.
    if not inside[indices[0]:indices[-1]+1].all():
        return None
    start, end = indices[0], indices[-1]
    entry = (points[start-1] + points[start]) / 2
    exit_point = (points[end] + points[end+1]) / 2
    direction = points[min(start+1, len(points)-1)] - points[max(start-1, 0)]
    direction /= max(float(np.linalg.norm(direction)), 1e-8)
    along = project(np.array([entry, exit_point]), path)[2]
    return entry, exit_point, direction, along


def _incoming_head(boundary, entry, direction, route):
    """Search native pixels for a tip at the entry, using the endpoint templates.

    Unlike endpoint orientation, the apex is constrained to this port. An
    unrelated stronger triangle elsewhere in the crop cannot hide a local tip.
    Masked pixels are allowed to take whichever value would best support each
    head. Negative evidence requires *all* these optimistic completions to fail.
    """
    factor, offset = boundary.factor, boundary.offset
    port = (entry - offset) / factor
    axis = direction / factor
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    area_scale = float(np.sqrt(np.prod(factor)))
    width = max(1., float(route.stroke_width) / area_scale)
    tolerance = max(2 * boundary.native_scale, 3 * width)
    radius = int(np.ceil(18 * width + tolerance + 3))
    lo = np.maximum(0, np.floor(port).astype(int) - radius)
    hi = np.minimum(boundary.white.size, np.ceil(port).astype(int) + radius + 1)
    rgb = np.asarray(boundary.white.crop(tuple(np.r_[lo, hi])))
    if not rgb.size:
        return dict(status='unknown', score=0., visible_fraction=0.)
    ink = _ink(rgb, boundary.native_scale)
    color = getattr(route, 'color', None)
    if color is not None:
        absorption = 255. - rgb.astype('float32')
        shaft = 255. - np.asarray(color, dtype='float32')
        strength = (absorption @ shaft) / max(float(shaft @ shaft), 1.)
        error = np.max(np.abs(absorption - strength[:, :, None] * shaft), axis=2)
        ink &= (strength > .5) & (error <= 32)
    yy, xx = np.indices(ink.shape)
    position = np.stack([xx+lo[0], yy+lo[1]], axis=-1)
    delta = position - port
    along, across = delta @ axis, delta @ normal
    apex = np.linalg.norm(delta, axis=2) <= tolerance
    # This rectangle summarizes text visibility only. Completeness of the
    # search is checked against each actual template's bounding box below.
    head_window = ((along >= -15*width-tolerance-3) & (along <= tolerance+3)
                   & (np.abs(across) <= 12*width+tolerance+3))
    mapped = position * factor + offset
    masked = cv2.remap(boundary.text, mapped[..., 0].astype('float32'),
                       mapped[..., 1].astype('float32'), cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    visible_fraction = float((~masked[head_window]).mean()) if head_window.any() else 0.
    heading = np.rad2deg(np.arctan2(axis[1], axis[0]))
    best_score, best_tip, best_possible = 0., None, 0.
    in_frame, search_complete, tested = True, True, 0
    for length in sorted(set(max(5, round(width*f)) for f in (4, 6, 8, 10, 12))):
        for aspect in (.55, .8, 1.):
            breadth = max(4, round(length*aspect))
            if breadth < 2.7 * width:
                continue
            for turn in (-24, -12, 0, 12, 24):
                template, (ax, ay) = _triangle(length, breadth, round(heading+turn))
                th, tw = template.shape
                # All allowable apex positions must have their entire template
                # available. A circle's bounding square is conservative here;
                # a clipped match must never certify that an arrowhead is absent.
                needed_lo = port-tolerance-np.array([ax, ay])
                needed_hi = port+tolerance+np.array([tw-1-ax, th-1-ay])
                in_frame &= bool((needed_lo >= 0).all() and
                                 (needed_hi < np.asarray(boundary.white.size)).all())
                search_complete &= bool((needed_lo >= lo).all() and (needed_hi < hi).all())
                if np.any(np.asarray(template.shape) > np.asarray(ink.shape)):
                    search_complete = False
                    continue
                tested += 1
                scores = cv2.matchTemplate(ink.astype('uint8'), template, cv2.TM_CCOEFF_NORMED)
                sh, sw = scores.shape
                scores[~apex[ay:ay+sh, ax:ax+sw]] = -1
                possible = _completion_upper_bound(ink, masked, template)
                possible[~apex[ay:ay+sh, ax:ax+sw]] = -1
                best_possible = max(best_possible, float(possible.max()))
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score > best_score:
                    best_score, best_tip = float(score), np.array([x+ax+lo[0], y+ay+lo[1]])
    search_complete &= in_frame and tested > 0
    status = ('supported' if best_score >= .72 else
              ('absent' if search_complete and best_possible < .72 else 'unknown'))
    return dict(status=status, score=round(best_score, 4),
                visible_fraction=round(visible_fraction, 4),
                masked_completion_upper_bound=round(best_possible, 4),
                search_window_in_image=in_frame,
                search_complete=bool(search_complete),
                tip_analysis=None if best_tip is None else (best_tip*factor+offset).tolist())


def terminal_evidence(boundary, disputed_node, directed_candidate, candidate_route, pool):
    """Return JSON-safe evidence for terminal, pass-through, or unknown.

    The caller separately verifies the new source port, unchanged arrowhead,
    old-route coverage, and competition between replacement nodes.  Here both
    explanations inspect the same disputed-frame region.  Missing or masked
    evidence is never counted as a negative arrowhead observation.
    """
    path = np.asarray(directed_candidate.points, dtype=float)
    geometry = _entry_exit(disputed_node, path, boundary.inputs.scale)
    result = dict(status='unknown', reasons=[], upstream_dashes=0, interior_dashes=0,
                  downstream_dashes=0, incoming_head=dict(status='unknown'))
    if geometry is None:
        result['reasons'].append('route_does_not_cross_frame_once')
        return result
    entry, exit_point, direction, crossing = geometry
    result.update(entry_analysis=entry.tolist(), exit_analysis=exit_point.tolist())
    measured = [pool[i] for i in candidate_route.dash_ids]
    if not measured:
        result['reasons'].append('no_measured_dashes')
        return result
    centers = np.array([d.center for d in measured])
    distances, tangents, along = project(centers, path)
    aligned = np.abs(np.einsum('ij,ij->i', np.array([d.tangent for d in measured]), tangents)) >= .95
    aligned &= distances <= max(2*boundary.inputs.scale, 3*candidate_route.stroke_width)
    pitch = float(candidate_route.pitch)
    if not np.isfinite(pitch) or pitch <= 0:
        result['reasons'].append('no_observed_dash_pitch')
        return result
    local = aligned & (along >= crossing[0]-4*pitch) & (along <= crossing[1]+4*pitch)
    upstream = local & (along < crossing[0])
    interior = local & (along >= crossing[0]) & (along <= crossing[1])
    downstream = local & (along > crossing[1])
    result.update(upstream_dashes=int(upstream.sum()), interior_dashes=int(interior.sum()),
                  downstream_dashes=int(downstream.sum()), dash_pitch_px=round(pitch, 4))
    ordered = np.sort(along[local])
    max_gap = float(np.diff(ordered).max()) if len(ordered) > 1 else float('inf')
    result['largest_dash_spacing_px'] = round(max_gap, 4) if np.isfinite(max_gap) else None
    result['incoming_head'] = _incoming_head(boundary, entry, direction, candidate_route)
    if result['incoming_head']['status'] == 'supported':
        result['status'] = 'terminal'
        result['reasons'].append('independent_incoming_arrowhead')
        return result
    enough = upstream.sum() >= 2 and interior.sum() >= 2 and downstream.sum() >= 2
    if not enough:
        result['reasons'].append('insufficient_independent_crossing_dashes')
    if max_gap > 1.7*pitch:
        result['reasons'].append('unsupported_gap_in_crossing')
    if result['incoming_head']['status'] != 'absent':
        result['reasons'].append('incoming_head_window_occluded')
    if not result['reasons']:
        result['status'] = 'pass_through'
    return result
