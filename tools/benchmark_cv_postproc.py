"""Classical CV post-processing baselines (Residual HoughLinesP & LSD) on Unlimited-SVG Reserve-60.

Provides learning-free, classical computer-vision post-processing baselines using the
exact same residual ink mask as our solid-arrow recovery module:
  1. Residual-HoughLinesP + Template: OpenCV probabilistic Hough line detector +
     geometric template arrowhead matcher (no skeleton junction splitting, no ArrowheadNet).
  2. Residual-LSD + WidthFlare: OpenCV Line Segment Detector (LSD) + classical
     endpoint ink-mass flare orientation heuristic.

Evaluates both on Reserve-60 with the unified 1-to-1 Hungarian full-graph evaluator
and spatial ground-truth precision.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import extract_svg_directed_edges, score_full_graph_batch
from evaluate_spatial_gt import (
    _edge_tip_and_boxes,
    _parse_svg_path_points,
    _point_to_bbox_dist,
    _svg_viewport,
)
from recover_arrows import already_drawn
from recovery_arrowhead_net import fit_native_transform
from recovery_endpoints import DirectedRoute, node_identity, orient_route
from recovery_inputs import load_inputs
from recovery_solid import SolidRoute


def _nearest_svg_node(pt: np.ndarray, inputs, max_dist: float):
    best_id, best_label, best_d = None, None, max_dist
    px, py = float(pt[0]), float(pt[1])
    for i, node in enumerate(inputs.nodes):
        # pointPolygonTest returns positive inside, negative outside
        dist_signed = cv2.pointPolygonTest(node.contour.astype(np.float32), (px, py), True)
        d = max(0.0, -float(dist_signed))
        if d <= best_d:
            best_d = d
            best_id = node_identity(node, i)
            best_label = node.label
    return best_id, best_label, best_d


def _width_flare_orient(p0: np.ndarray, p1: np.ndarray, residual: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Classical heuristic: arrowhead end has significantly higher local ink mass than tail end."""
    h, w = residual.shape[:2]

    def _mass(pt):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        return float(residual[y0:y1, x0:x1].sum())

    m0, m1 = _mass(p0), _mass(p1)
    if m0 < 4.0 and m1 < 4.0:
        return None
    if m1 >= 1.35 * max(m0, 1.0):
        return p0, p1
    if m0 >= 1.35 * max(m1, 1.0):
        return p1, p0
    return None


def _run_cv_baselines_one(task):
    sha, png_p, svg_bytes = task
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "in.svg"
        sp.write_bytes(svg_bytes)
        inputs = load_inputs(Path(png_p), sp)

    scale = float(inputs.scale)
    dil_k = max(5, int(round(4.0 * scale)) | 1)
    explained = cv2.dilate(inputs.predicted_ink.astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)) > 0
    residual = (inputs.ink & (~explained) & (~inputs.node_mask)).astype(np.uint8)
    residual_u8 = (residual * 255).astype(np.uint8)

    min_len = max(20.0, 12.0 * scale)
    attach_tol = max(22.0, 12.0 * scale)
    vb_x, vb_y, _, _ = _svg_viewport(svg_bytes)

    def _to_svg_d(pts: np.ndarray) -> str:
        parts = []
        for idx, (x, y) in enumerate(pts):
            sx, sy = float(x) / scale + vb_x, float(y) / scale + vb_y
            parts.append(f"{'M' if idx == 0 else 'L'} {sx:.2f} {sy:.2f}")
        return " ".join(parts)

    # --- Method 1: Residual-HoughLinesP + Template ---
    hough_added = []
    seen_pairs = set()
    lines = cv2.HoughLinesP(
        residual_u8,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(18, int(round(12 * scale))),
        minLineLength=int(round(min_len)),
        maxLineGap=max(6, int(round(4 * scale))),
    )
    if lines is not None:
        segs = sorted(
            [np.array([[x1, y1], [x2, y2]], dtype=np.float64) for x1, y1, x2, y2 in lines.reshape(-1, 4)],
            key=lambda s: float(np.linalg.norm(s[1] - s[0])),
            reverse=True,
        )[:120]
        for seg in segs:
            route = SolidRoute(
                points=seg,
                dash_count=1,
                dash_length=max(8.0, 4.0 * scale),
                pitch=max(8.0, 4.0 * scale),
                stroke_width=max(1.5, scale),
                novel_fraction=1.0,
                color=None,
            )
            arrow = orient_route(route, inputs, orientation="template", extended_attachment=False)
            if arrow is None:
                continue
            pair = tuple(sorted((str(arrow.source_id), str(arrow.target_id))))
            if pair in seen_pairs or already_drawn(arrow, route, inputs, inputs.predicted_shafts):
                continue
            seen_pairs.add(pair)
            hough_added.append(dict(
                source=arrow.source,
                target=arrow.target,
                d=_to_svg_d(np.asarray(arrow.points, dtype=float)),
                is_solid=True,
                score=float(getattr(arrow, "confidence", 1.0)),
            ))

    # --- Method 2: Residual-LSD + WidthFlare ---
    lsd_added = []
    seen_lsd = set()
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lsd_lines = lsd.detect(residual_u8)[0]
    if lsd_lines is not None:
        segs = []
        for x1, y1, x2, y2 in lsd_lines.reshape(-1, 4):
            length = math.hypot(x2 - x1, y2 - y1)
            if length >= min_len:
                segs.append((length, np.array([[x1, y1], [x2, y2]], dtype=np.float64)))
        segs.sort(key=lambda t: t[0], reverse=True)
        rad = max(5, int(round(5.0 * scale)))
        for _, seg in segs[:120]:
            p0, p1 = seg[0], seg[1]
            n0, l0, _ = _nearest_svg_node(p0, inputs, attach_tol)
            n1, l1, _ = _nearest_svg_node(p1, inputs, attach_tol)
            if not n0 or not n1 or n0 == n1:
                continue
            pair = tuple(sorted((n0, n1)))
            if pair in seen_lsd:
                continue
            flared = _width_flare_orient(p0, p1, residual, radius=rad)
            if flared is None:
                continue
            tail, tip = flared
            if np.allclose(tail, p0):
                src_id, src_lbl, tgt_id, tgt_lbl = n0, l0, n1, l1
            else:
                src_id, src_lbl, tgt_id, tgt_lbl = n1, l1, n0, l0
            route = SolidRoute(
                points=np.vstack([tail, tip]),
                dash_count=1,
                dash_length=max(8.0, 4.0 * scale),
                pitch=max(8.0, 4.0 * scale),
                stroke_width=max(1.5, scale),
                novel_fraction=1.0,
                color=None,
            )
            arrow = DirectedRoute(src_lbl, tgt_lbl, [tail.tolist(), tip.tolist()], 1.0, {},
                                  source_id=src_id, target_id=tgt_id)
            if already_drawn(arrow, route, inputs, inputs.predicted_shafts):
                continue
            seen_lsd.add(pair)
            lsd_added.append(dict(
                source=src_lbl,
                target=tgt_lbl,
                d=_to_svg_d(np.vstack([tail, tip])),
                is_solid=True,
                score=1.0,
            ))

    return sha, hough_added, lsd_added


def _score_added_spatial(added_by_sha, annos, vp_by_sha, size_by_sha, tip_tol=32.0, src_tol=45.0):
    tp = rev = fp = 0
    for sha, added in added_by_sha.items():
        anno = annos.get(sha)
        vp = vp_by_sha.get(sha)
        nsz = size_by_sha.get(sha)
        if not anno or not vp or not nsz:
            continue
        x0, y0, vw, vh = vp
        scale = 2.0
        aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
        factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))
        nodes_by_id = {n["id"]: n for n in anno.get("nodes", [])}
        for a in added:
            svg_pts = _parse_svg_path_points(a["d"])
            if len(svg_pts) < 2:
                continue
            ana_pts = np.column_stack([(svg_pts[:, 0] - x0) * scale, (svg_pts[:, 1] - y0) * scale])
            nat_pts = (ana_pts - offset) / factor
            p_src, p_tgt = nat_pts[0], nat_pts[-1]
            hit_fwd, hit_rev = False, False
            for e in anno.get("edges", []):
                tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
                if tip_pt is None:
                    continue
                d_tip_fwd = float(np.linalg.norm(p_tgt - tip_pt))
                d_tip_rev = float(np.linalg.norm(p_src - tip_pt))
                d_src_fwd = 1e9
                if src_box:
                    d_src_fwd = min(d_src_fwd, _point_to_bbox_dist(p_src, src_box))
                if src_pt is not None:
                    d_src_fwd = min(d_src_fwd, float(np.linalg.norm(p_src - src_pt)))
                if d_tip_fwd <= tip_tol and d_src_fwd <= src_tol:
                    hit_fwd = True
                    break
                if d_tip_rev <= tip_tol:
                    d_src_rev = 1e9
                    if src_box:
                        d_src_rev = min(d_src_rev, _point_to_bbox_dist(p_tgt, src_box))
                    if src_pt is not None:
                        d_src_rev = min(d_src_rev, float(np.linalg.norm(p_tgt - src_pt)))
                    if d_src_rev <= src_tol:
                        hit_rev = True
            if hit_fwd:
                tp += 1
            elif hit_rev:
                rev += 1
            else:
                fp += 1
    tot = tp + rev + fp
    return dict(
        added_total=tot,
        spatial_tp=tp,
        spatial_rev=rev,
        spatial_fp=fp,
        spatial_precision=round(tp / max(tot, 1), 4),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "reserve-cv-postproc-baselines.json")
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == "reserve"]
    reserve_shas = {d["image_sha256"] for d in samples}

    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in reserve_shas:
                    png_by_sha[h] = str(fp)
                    with Image.open(fp) as im:
                        size_by_sha[h] = im.size

    annos = {}
    for root, _, fs in os.walk(args.repo / "experiments/reserve-annotations"):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    crossings_by_sid = {}
    with open(args.repo / "experiments/paired-validation/reserve-crossings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crossings_by_sid.setdefault(r["sample_id"], []).append((r["edge_a"], r["edge_b"]))

    raw_bytes, raw_edges, vp_by_sha = {}, {}, {}
    with tarfile.open(args.repo / "experiments/paired-validation/reserve-60.tar.gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha in reserve_shas and svg_name in members and st.get("final_svg_valid"):
                sb = tf.extractfile(members[svg_name]).read()
                raw_bytes[sha] = sb
                raw_edges[sha] = extract_svg_directed_edges(sb)
                vp_by_sha[sha] = _svg_viewport(sb)

    t0 = time.perf_counter()
    tasks = [(sha, png_by_sha[sha], sb) for sha, sb in raw_bytes.items() if sha in png_by_sha]
    hough_map, lsd_map = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sha, ha, la in ex.map(_run_cv_baselines_one, tasks):
            if ha:
                hough_map[sha] = ha
            if la:
                lsd_map[sha] = la
    dt = time.perf_counter() - t0
    print(f"Finished CV post-proc baselines on {len(tasks)} Reserve-60 diagrams in {dt:.1f}s.")

    report = {"elapsed_sec": round(dt, 1), "methods": {}}
    for name, amap in [
        ("Unlimited-SVG (Raw)", {}),
        ("Unlimited-SVG + Residual-HoughLinesP+Template", hough_map),
        ("Unlimited-SVG + Residual-LSD+WidthFlare", lsd_map),
    ]:
        fg = score_full_graph_batch(raw_edges, amap, samples, annos, size_by_sha, crossings_by_sid)
        sp = _score_added_spatial(amap, annos, vp_by_sha, size_by_sha) if amap else None
        report["methods"][name] = {"full_graph": fg, "added_spatial": sp}
        sp_str = f" | Add: {sp['spatial_tp']}/{sp['added_total']} TP ({sp['spatial_precision']*100:.1f}%, REV={sp['spatial_rev']})" if sp else ""
        print(
            f"{name:46s} | TP={fg['TP']:4d} REV={fg['REV']:3d} P={fg['precision']*100:5.1f}% "
            f"R={fg['recall']*100:5.1f}% F1={fg['f1']*100:5.1f}% X-Comp={fg['complete_crossings']:2d}/{fg['crossings_total']}{sp_str}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved CV post-proc baseline report to", args.out)


if __name__ == "__main__":
    main()
