"""Propose missing directed dashed arrows from a bitmap and its predicted SVG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from recovery_inputs import load_inputs
from recovery_trace import propose_routes
from recovery_endpoints import orient_route, _node_attachment, _outward, node_identity
from recovery_native import extract_native
from recovery_guards import verify_nodes, duplicate_by_ports
from recovery_ownership import StrokeOwnership
from recovery_recheck import EndpointRecheck


SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def tag(name):
    return f"{{{SVG}}}{name}"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def arclength_samples(points):
    pts = np.asarray(points, dtype=float)
    lengths = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    stops = np.linspace(0, lengths[-1], 32)
    return np.column_stack([np.interp(stops, lengths, axis) for axis in pts.T])


def already_drawn(arrow, route, inputs, shafts, *, port_dedup=False):
    """Veto a nearby directed copy, permitting small shifts along node borders."""
    if port_dedup and duplicate_by_ports(arrow, route, inputs, shafts, arclength_samples):
        return True
    samples = arclength_samples(arrow.points)
    keyed = getattr(arrow, 'source_id', None) is not None and getattr(arrow, 'target_id', None) is not None
    nodes = {node_identity(n, i) if keyed else n.label: n for i, n in enumerate(inputs.nodes)}
    source_key = arrow.source_id if keyed else arrow.source
    target_key = arrow.target_id if keyed else arrow.target
    # A single dash is shorter than its period. Use the observed period of
    # the actual dash train as the unit of positional uncertainty.
    tolerance = max(2 * route.pitch, 4 * route.stroke_width)
    for shaft in shafts:
        if len(shaft) < 2:
            continue
        # Both ends of the existing shaft must also approach the same nodes
        # in the same direction. Otherwise two crossing arrows can look close.
        if any(label in nodes and cv2.pointPolygonTest(nodes[label].contour.astype("float32"),
                                                       tuple(map(float, xy)), True) < -tolerance
               for xy, label in ((shaft[0], source_key), (shaft[-1], target_key))):
            continue
        other = arclength_samples(shaft)
        distances = np.linalg.norm(samples[:, None] - other[None, :], axis=2)
        separation = max(np.median(distances.min(axis=0)), np.median(distances.min(axis=1)))
        if separation > tolerance:
            continue
        # Preserve two separate parallel connections when there is also
        # independent raster support along the existing route away from the
        # candidate. Otherwise the near copy is consistent with layout drift.
        distinct = other[distances.min(axis=0) > 3 * route.stroke_width]
        if len(distinct) >= len(other) / 2:
            radius = max(1, round(route.stroke_width))
            support = []
            for x, y in np.rint(distinct).astype(int):
                patch = inputs.ink[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
                support.append(patch.any())
            if np.mean(support) >= 0.5:
                continue
        return True
    return False


def add_arrow(root, used_ids, points, color, width, dash, pitch, source, target, *, is_solid=False):
    number = len(used_ids)
    marker_id = f"raster-arrow-tip-{number}"
    while marker_id in used_ids:
        number += 1
        marker_id = f"raster-arrow-tip-{number}"
    used_ids.add(marker_id)
    defs = root.find(tag("defs"))
    if defs is None:
        defs = ET.SubElement(root, tag("defs"))
    marker = ET.SubElement(defs, tag("marker"), id=marker_id, viewBox="0 0 8 6",
                           markerWidth=f"{5*width:.3f}", markerHeight=f"{3.75*width:.3f}",
                           refX="8", refY="3", orient="auto", markerUnits="userSpaceOnUse")
    ET.SubElement(marker, tag("path"), d="M0 0 L8 3 L0 6 Z", fill=color)
    path = "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in points)
    attrib = {
        "stroke-width": f"{width:.3f}",
        "marker-end": f"url(#{marker_id})",
        "data-recovery-source": source,
        "data-recovery-target": target,
    }
    if not is_solid:
        attrib["stroke-dasharray"] = f"{dash:.3f} {max(width, pitch-dash):.3f}"
    ET.SubElement(root, tag("path"), d=path, fill="none", stroke=color, attrib=attrib)
    return path


def recover(png, svg, *, method="v2", trace_geometry=False, extraction="resized", tile_size=1024,
            node_check=False, port_dedup=False, stroke_dedup=False, endpoint_recheck=False,
            endpoint_search=False, orientation="template", extended_attachment=False,
            solid_recovery=False, direction_audit=False):
    if extraction not in {"resized", "native"}:
        raise ValueError("extraction must be resized or native")
    if orientation not in {"template", "learned", "hybrid"}:
        raise ValueError("orientation must be template, learned, or hybrid")
    if stroke_dedup and (extraction != "native" or port_dedup or node_check):
        raise ValueError("stroke_dedup requires native extraction and unchanged node/port guards")
    if endpoint_recheck and not stroke_dedup:
        raise ValueError("endpoint_recheck requires stroke_dedup with native extraction")
    if endpoint_search and not endpoint_recheck:
        raise ValueError("endpoint_search requires endpoint_recheck")
    original = svg.read_bytes()
    root = ET.fromstring(original)
    inputs = load_inputs(png, svg)
    native_rgb = None
    if orientation != "template" or extended_attachment or direction_audit:
        from recovery_arrowhead_net import load_native_rgb
        native_rgb = load_native_rgb(png)
    flipped_edges = []
    if direction_audit:
        from recovery_direction_audit import audit_and_flip_directions
        flipped_edges = audit_and_flip_directions(root, inputs, native_rgb)
    node_evidence = verify_nodes(png, inputs) if node_check else []
    stages = {}
    dashes = extract_native(png, inputs, stages, tile_size) if extraction == "native" else None
    ownership = StrokeOwnership(dashes, inputs) if stroke_dedup else None
    recheck = EndpointRecheck(png, inputs, dashes, method, search_unknown=endpoint_search) if endpoint_recheck else None
    endpoint_decisions, deferred_endpoints = [], 0
    stroke_decisions, deferred = [], 0
    geometry = {"route_decisions": []} if trace_geometry else None
    routes = propose_routes(inputs.ink, inputs.predicted_ink, inputs.node_mask,
                            rgb=inputs.original_rgb, method=method, stages=stages, geometry=geometry,
                            extracted_dashes=dashes)
    if solid_recovery:
        from recovery_solid import propose_solid_routes
        solid_routes = propose_solid_routes(inputs.ink, inputs.predicted_ink, inputs.node_mask,
                                            rgb=inputs.original_rgb, scale=inputs.scale)
        stages["solid_candidates"] = len(solid_routes)
        routes = list(routes) + solid_routes
    if geometry is not None:
        geometry["routes"] = [dict(points=route.points.tolist(), dash_length=route.dash_length,
                                   stroke_width=route.stroke_width, dash_ids=list(route.dash_ids)) for route in routes]
        geometry["route_end_nodes"] = []
        for route in routes:
            attachments = []
            for points in (route.points, route.points[::-1]):
                direction = _outward(points, 1.5 * route.dash_length)
                match = _node_attachment(inputs.nodes, points[0], direction,
                                         max(8 * inputs.scale, 4 * route.dash_length), route.stroke_width)
                attachments.append(match[1] if match else None)
            geometry["route_end_nodes"].append(attachments)
    used_ids = {e.attrib["id"] for e in root.iter() if "id" in e.attrib}
    additions = []
    shafts = list(inputs.predicted_shafts)
    duplicates = 0
    for route in routes:
        arrow = orient_route(route, inputs, orientation=orientation, native_rgb=native_rgb,
                             extended_attachment=extended_attachment)
        if arrow is None:
            if geometry is not None:
                geometry["route_decisions"].append("orientation")
            continue
        active_inputs, active_ownership = inputs, ownership
        endpoint_decision = None
        if recheck:
            # Preserve established duplicate decisions before spending evidence
            # on an arrow that would never be added by the baseline.
            pre = ownership.decide(arrow, route, shafts)
            if pre['status'] == 'duplicate' or (pre['status'] == 'unrelated' and
                                                already_drawn(arrow, route, inputs, shafts)):
                duplicates += 1
                stroke_decisions.append(dict(source=arrow.source, target=arrow.target, **pre))
                if geometry is not None:
                    geometry['route_decisions'].append('duplicate')
                continue
            if pre['status'] == 'uncertain':
                deferred += 1
                pre['candidate_points_svg'] = [inputs.to_svg(p) for p in arrow.points]
                stroke_decisions.append(dict(source=arrow.source, target=arrow.target, **pre))
                if geometry is not None:
                    geometry['route_decisions'].append('deferred_duplicate')
                continue
            arrow, route, active_inputs, trial_ownership, endpoint_decision = recheck.review(arrow, route)
            endpoint_decisions.append(endpoint_decision)
            if endpoint_decision['action'] == 'deferred':
                endpoint_decision['final_outcome'] = 'deferred_endpoint'
                deferred_endpoints += 1
                if geometry is not None:
                    geometry['route_decisions'].append('deferred_endpoint')
                continue
            if trial_ownership is not None:
                active_ownership = trial_ownership
        decision = active_ownership.decide(arrow, route, shafts) if active_ownership else dict(status="unrelated")
        if ownership:
            if decision['status'] == 'uncertain':
                decision['candidate_points_svg'] = [inputs.to_svg(p) for p in arrow.points]
            stroke_decisions.append(dict(source=arrow.source, target=arrow.target, dashes=route.dash_count, **decision))
        if decision['status'] == 'uncertain':
            if endpoint_decision is not None:
                endpoint_decision['final_outcome'] = 'deferred_duplicate'
            deferred += 1
            if geometry is not None:
                geometry['route_decisions'].append('deferred_duplicate')
            continue
        duplicate = decision['status'] == 'duplicate' or (decision['status'] == 'unrelated' and
                        already_drawn(arrow, route, active_inputs, shafts, port_dedup=port_dedup))
        if duplicate:
            if endpoint_decision is not None:
                endpoint_decision['final_outcome'] = 'duplicate'
            duplicates += 1
            if geometry is not None:
                geometry["route_decisions"].append("duplicate")
            continue
        if geometry is not None:
            geometry["route_decisions"].append("added")
        shafts.append(arrow.points)
        if endpoint_decision is not None:
            endpoint_decision['final_outcome'] = 'added'
        points = [inputs.to_svg(p) for p in arrow.points]
        rgb = route.color if route.color is not None else (0, 0, 0)
        color = "#" + "".join(f"{round(float(channel)):02x}" for channel in rgb)
        path = add_arrow(root, used_ids, points, color, route.stroke_width/inputs.scale,
                         route.dash_length/inputs.scale, route.pitch/inputs.scale, arrow.source, arrow.target,
                         is_solid=bool(getattr(route, "is_solid", False)))
        additions.append(dict(source=arrow.source, target=arrow.target, source_id=arrow.source_id,
                              target_id=arrow.target_id, d=path, is_solid=bool(getattr(route, "is_solid", False)),
                              dashes=route.dash_count, unexplained_fraction=route.novel_fraction,
                              arrow_score=float(arrow.arrow_score), evidence=arrow.evidence))
    result = ET.tostring(root, encoding="utf-8") if (additions or flipped_edges) else original
    stages.update(rejected_orientation=len(routes)-duplicates-deferred-deferred_endpoints-len(additions),
                  rejected_duplicate=duplicates, deferred_duplicates=deferred,
                  deferred_endpoints=deferred_endpoints, added=len(additions), flipped=len(flipped_edges))
    report = dict(input_sha256=digest(png.read_bytes()), prediction_sha256=digest(original),
                  method=method, extraction=extraction, orientation=orientation, stages=stages,
                  candidate_count=len(routes), skipped_duplicates=duplicates, added=additions,
                  flipped_edges=flipped_edges)
    report.update(node_check=node_check, port_dedup=port_dedup, node_evidence=node_evidence)
    report.update(stroke_dedup=stroke_dedup, stroke_decisions=stroke_decisions)
    report.update(endpoint_recheck=endpoint_recheck, endpoint_search=endpoint_search,
                  endpoint_decisions=endpoint_decisions)
    if geometry is not None:
        report["trace_frame"] = dict(scale=inputs.scale, origin=inputs.origin, shift=inputs.registration_shift_px)
        report["trace_geometry"] = geometry
    return result, report


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("png", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--method", choices=["v1", "v2"], default="v2",
                   help="choose the frozen baseline (v1) or enable periodic gap matching (v2)")
    p.add_argument("--trace-geometry", action="store_true",
                   help="include dash centers, chain membership and per-candidate decisions in the report")
    p.add_argument("--extraction", choices=["resized", "native"], default="resized",
                   help="detect dashes after resizing or in original PNG tiles")
    p.add_argument("--tile-size", type=int, default=1024, help="native tile core size in pixels")
    p.add_argument("--node-check", action="store_true", help="require original PNG contour support for candidate nodes")
    p.add_argument("--port-dedup", action="store_true", help="deduplicate via tangent-based node port matching")
    p.add_argument("--stroke-dedup", action="store_true", help="associate competing arrows with native raster dash chains")
    p.add_argument("--endpoint-recheck", action="store_true", help="compare terminal and pass-through node hypotheses")
    p.add_argument("--endpoint-search", action="store_true",
                   help="search unknown source endpoints and compare incoming terminal evidence")
    p.add_argument("--orientation", choices=["template", "learned", "hybrid"], default="template",
                   help="arrowhead orientation backend: template (baseline), learned (native CNN), or hybrid")
    p.add_argument("--extended-attachment", action="store_true",
                   help="enable ink-gated extended SVG attachment and native PNG node fallback")
    p.add_argument("--solid-recovery", action="store_true",
                   help="extract unexplained solid arrow shafts and stitch across crossings")
    p.add_argument("--direction-audit", action="store_true",
                   help="audit existing predicted SVG arrows with ArrowheadNet and flip confirmed reversals")
    args = p.parse_args()
    if len({v.resolve() for v in [args.png, args.prediction, args.out, args.report]}) != 4:
        p.error("input, prediction and output paths must be distinct")
    result, report = recover(args.png, args.prediction, method=args.method, trace_geometry=args.trace_geometry,
                             extraction=args.extraction, tile_size=args.tile_size,
                             node_check=args.node_check, port_dedup=args.port_dedup, stroke_dedup=args.stroke_dedup,
                             endpoint_recheck=args.endpoint_recheck, endpoint_search=args.endpoint_search,
                             orientation=args.orientation, extended_attachment=args.extended_attachment,
                             solid_recovery=args.solid_recovery, direction_audit=args.direction_audit)
    atomic_write(args.out, result)
    atomic_write(args.report, (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print(f"{report['candidate_count']} candidate routes; {len(report['added'])} additions")


if __name__ == "__main__":
    main()
