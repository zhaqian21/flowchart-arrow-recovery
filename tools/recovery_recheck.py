"""Compare terminal-node and annotation-pass-through endpoint hypotheses."""
from dataclasses import replace
import math

import cv2
import numpy as np

from recovery_boundary import BoundaryEvidence, _outline_samples
from recovery_endpoints import node_identity, orient_route, _closest_boundary, _outward
from recovery_inputs import _ink
from recovery_trace import Dash, _extract_dashes, propose_routes
from recovery_ownership import project, StrokeOwnership
from recovery_terminal import terminal_evidence


class EndpointRecheck:
    def __init__(self, png, inputs, dashes, method="v2", *, search_unknown=False):
        self.inputs, self.dashes, self.method = inputs, dashes, method
        self.search_unknown = search_unknown
        self.boundary = BoundaryEvidence(png, inputs)
        self.nodes = {node_identity(n, i): n for i, n in enumerate(inputs.nodes)}
        self.trials = {}

    def released_trial(self, uid, route):
        """Release only one frame in a bounded region, preserving all text masks."""
        inputs, boundary = self.inputs, self.boundary
        node = self.nodes[uid]
        box = np.asarray(node.bbox).reshape(2, 2)
        radius = max(12 * route.pitch, 1.5 * np.linalg.norm(box[1] - box[0]), 8 * inputs.scale)
        h, w = inputs.ink.shape
        lower = np.maximum(0, np.floor(box[0] - radius)).astype(int)
        upper = np.minimum([w, h], np.ceil(box[1] + radius)).astype(int)
        cache_key = (uid, tuple(lower), tuple(upper))
        if cache_key in self.trials:
            return self.trials[cache_key]
        mask = inputs.text_mask.astype("uint8").copy()
        nodes = [n for key, n in self.nodes.items() if key != uid]
        for n in nodes:
            cv2.fillPoly(mask, [np.rint(n.contour).astype("int32")], 1)
        # Keep the original mask everywhere outside the bounded hypothesis.
        scoped = inputs.node_mask.copy()
        scoped[lower[1]:upper[1], lower[0]:upper[0]] = mask[lower[1]:upper[1], lower[0]:upper[0]]
        trial = replace(inputs, nodes=nodes, node_mask=scoped)
        factor, offset = boundary.factor, boundary.offset
        native_lo = np.maximum(0, np.floor((lower - offset) / factor)).astype(int)
        native_hi = np.minimum(boundary.white.size, np.ceil((upper - offset) / factor)).astype(int)
        extent = max(w, h) / (16 * min(factor))
        halo = math.ceil(extent) + max(1, round(2 * boundary.native_scale)) + 2
        lo = np.maximum(0, native_lo - halo)
        hi = np.minimum(boundary.white.size, native_hi + halo)
        rgb = np.asarray(boundary.white.crop(tuple(np.r_[lo, hi])))
        xs = np.arange(lo[0], hi[0], dtype="float32") * factor[0] + offset[0]
        ys = np.arange(lo[1], hi[1], dtype="float32") * factor[1] + offset[1]
        mx, my = np.meshgrid(xs.astype("float32"), ys.astype("float32"))
        local_mask = cv2.remap(scoped.astype("uint8"), mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
        found = _extract_dashes(_ink(rgb, boundary.native_scale), local_mask, rgb, {}, max_extent=extent,
                                tile_edges=(lo[0] > 0, lo[1] > 0,
                                            hi[0] < boundary.white.size[0], hi[1] < boundary.white.size[1]))
        pool = [d for d in self.dashes if not np.all((d.center >= lower) & (d.center < upper))]
        for d in found:
            center = (d.center + lo) * factor + offset
            if not np.all((center >= lower) & (center < upper)):
                continue
            vector = d.tangent * factor
            along_scale = float(np.linalg.norm(vector))
            pool.append(Dash(center, vector / along_scale, d.length * along_scale,
                             d.width * float(np.prod(factor)) / along_scale, d.color))
        pool.sort(key=lambda d: (d.center[1], d.center[0]))
        routes = propose_routes(inputs.ink, inputs.predicted_ink, scoped, rgb=inputs.original_rgb,
                                method=self.method, extracted_dashes=pool)
        result = (trial, pool, routes, dict(released_node=uid, region_analysis=[lower.tolist(), upper.tolist()]))
        self.trials[cache_key] = result
        return result

    def review(self, arrow, route):
        ids = [arrow.source_id, arrow.target_id]
        evidence = [
            self.boundary.check(self.nodes[uid]) if uid in self.nodes else dict(status="supported", source="native_fallback")
            for uid in ids
        ]
        decision = dict(action="keep", before=dict(source_id=ids[0], target_id=ids[1]),
                        source_evidence=evidence[0], target_evidence=evidence[1], alternatives=[])
        original = (arrow, route, self.inputs, None)
        if all(e['status'] == 'supported' for e in evidence):
            return (*original, decision)
        decision.update(action="deferred", candidate_points_svg=[self.inputs.to_svg(p) for p in arrow.points])
        # Uncertainty permits a read-only search, not an endpoint change. The
        # terminal explanation remains a competitor until local evidence can
        # distinguish it from a single arrow passing through an annotation.
        search_unknown = getattr(self, 'search_unknown', False)
        source_search = evidence[0]['status'] == 'contradicted' or (
            search_unknown and evidence[0]['status'] == 'unknown')
        if source_search and evidence[1]['status'] == 'supported':
            trial, pool, alternatives, region = self.released_trial(ids[0], route)
            decision.update(region)
            decision.update(search_attempted=True, searched_routes=len(alternatives),
                            unoriented_routes=0, unrelated_routes=0)
            old_points = np.asarray(route.points)
            accepted = []
            for candidate in alternatives:
                new = orient_route(candidate, trial)
                if new is None:
                    decision['unoriented_routes'] += 1
                    continue
                if new.target_id != ids[1] or new.source_id == ids[0]:
                    decision['unrelated_routes'] += 1
                    continue
                boundary = self.boundary.check(self.nodes[new.source_id])
                outline, _ = _outline_samples(self.nodes[new.source_id].contour)
                port_arc = int(np.argmin(np.linalg.norm(outline - new.points[0], axis=1))) // 8
                source_port = (boundary['arcs'][port_arc]['supported'] >= 3 and
                               new.evidence['source_extension_px'] <=
                               max(2*self.inputs.scale, 1.7*candidate.pitch))
                projection = project(old_points, new.points)
                coverage = float(np.mean(projection[0] <= max(2*self.inputs.scale, 3*route.stroke_width)))
                tip_distance = float(np.linalg.norm(np.asarray(new.points[-1]) - arrow.points[-1]))
                observed = [pool[i].center for i in candidate.dash_ids
                            if cv2.pointPolygonTest(self.nodes[ids[0]].contour,
                                                    tuple(map(float, pool[i].center)), False) >= 0]
                requirements = dict(source_boundary=boundary['status'] == 'supported',
                    source_port=bool(source_port), original_route=coverage >= .8,
                    interior_strokes=len(observed) >= 2,
                    same_arrowhead=tip_distance <= max(2*self.inputs.scale, 3*route.stroke_width))
                comparison = None
                if search_unknown:
                    comparison = terminal_evidence(self.boundary, self.nodes[ids[0]], new, candidate, pool)
                    requirements['pass_through_over_terminal'] = comparison['status'] == 'pass_through'
                valid = all(requirements.values())
                decision['alternatives'].append(dict(source_id=new.source_id, target_id=new.target_id,
                    boundary=boundary, original_route_coverage=round(coverage, 4),
                    source_port_supported=bool(source_port),
                    tip_distance_px=round(tip_distance, 4), observed_pass_through_dashes=len(observed),
                    observed_centers_analysis=[p.tolist() for p in observed],
                    terminal_evidence=comparison,
                    rejection_reasons=[key for key, value in requirements.items() if not value], accepted=valid))
                if valid:
                    accepted.append((new, candidate))
            # A unique replacement must be supported; competing explanations abstain.
            if len(accepted) == 1:
                new, candidate = accepted[0]
                decision.update(action="reattach", after=dict(source_id=new.source_id, target_id=new.target_id),
                                replacement_points_svg=[self.inputs.to_svg(p) for p in new.points])
                return new, candidate, trial, StrokeOwnership(pool, trial), decision
        elif evidence[0]['status'] == 'supported' and evidence[1]['status'] == 'contradicted':
            # Target identity may shift locally, but tracing must never extend
            # beyond the observed arrowhead in order to invent a new target.
            tip = np.asarray(arrow.points[-1])
            direction = _outward(np.asarray(arrow.points)[::-1], 1.5*route.dash_length)
            candidates = []
            for uid, node in self.nodes.items():
                if uid in ids:
                    continue
                hit = _closest_boundary(node, tip, direction, max(6*self.inputs.scale, 1.5*route.dash_length))
                if hit is None:
                    continue
                boundary = self.boundary.check(node)
                border_distance = abs(cv2.pointPolygonTest(node.contour, tuple(map(float, tip)), True))
                contour_points, _ = _outline_samples(node.contour)
                arc = int(np.argmin(np.linalg.norm(contour_points - tip, axis=1))) // 8
                supported_port = (border_distance <= max(self.inputs.scale, 2*route.stroke_width)
                                  and boundary.get('arcs', [])[arc]['supported'] >= 3)
                decision['alternatives'].append(dict(source_id=ids[0], target_id=uid, boundary=boundary,
                                                      tip_distance_px=round(hit[0], 4),
                                                      supported_port=bool(supported_port)))
                if boundary['status'] == 'supported' and supported_port:
                    candidates.append((uid, node))
            if len(candidates) == 1:
                uid, node = candidates[0]
                new = replace(arrow, target=node.label, target_id=uid)
                retained = [n for key, n in self.nodes.items() if key != ids[1]]
                mask = self.inputs.text_mask.astype('uint8').copy()
                for n in retained:
                    cv2.fillPoly(mask, [np.rint(n.contour).astype('int32')], 1)
                trial = replace(self.inputs, nodes=retained, node_mask=mask.astype(bool))
                decision.update(action='reattach', after=dict(source_id=ids[0], target_id=uid),
                                replacement_points_svg=[self.inputs.to_svg(p) for p in new.points])
                return new, route, trial, StrokeOwnership(self.dashes, trial), decision
        return (*original, decision)
