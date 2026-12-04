"""BPMN-VLM (202 industrial business process diagrams, 4,686 GT edges) Benchmark: Exp A & Exp B.

Runs two comprehensive zero-shot OOD evaluations across all 202 BPMN-VLM diagrams:
  Exp A (Semantic-less Upstreams + Ours):
    - VTracer (Raw -> +ours_full)
    - CV-FlowVec (Raw -> +ours_full)
    Evaluated via 1-to-1 Hungarian matching against exact BPMN DI pixel ground truth.
  Exp B (OOD Stress Tests vs Classical CV Baselines):
    - B1: Multi-level (10% / 25% / 50%) random direction-flip audit:
          WidthFlare (Classical CV) vs ArrowheadNet Audit (Ours).
    - B2: 25% missing-arrow recovery on BPMN diagrams:
          Template-Only vs Residual-HoughLinesP+Template vs Residual-LSD+WidthFlare vs Ours Full.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import svgelements as se

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from benchmark_cv_postproc import _nearest_svg_node, _width_flare_orient
from benchmark_vfig_multilevel import _score_flips, _width_flare_audit
from benchmark_vfig_ood import _collect_arrow_elems
from evaluate_full_graph import extract_svg_directed_edges
from evaluate_spatial_gt import _edge_tip_and_boxes, _parse_svg_path_points, _point_to_bbox_dist
from recover_arrows import already_drawn, recover
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import _reverse_svg_element, audit_and_flip_directions
from recovery_endpoints import DirectedRoute, orient_route
from recovery_inputs import load_inputs
from recovery_solid import SolidRoute
from upstream_baselines import generate_cv_flowvec_svg, generate_vtracer_svg


def _match_against_bpmn_gt(added_list: list[dict], anno: dict, *, tip_tol: float = 28.0, src_tol: float = 40.0):
    """1-to-1 Hungarian matching of SVG-space recovered edges against BPMN pixel GT (1:1 SVG=PNG)."""
    gt_edges = anno["edges"]
    nodes_by_id = {n["id"]: n for n in anno["nodes"]}
    pred_pts = []
    for a in added_list:
        pts = _parse_svg_path_points(a["d"])
        if len(pts) >= 2:
            pred_pts.append((pts[0], pts[-1], bool(a.get("is_solid", False))))

    ng, np_ = len(gt_edges), len(pred_pts)
    if ng == 0 or np_ == 0:
        return dict(pred=np_, tp=0, rev=0, fp=np_, dashed_tp=0, solid_tp=0, matched_ids=[])

    BIG = 1e6
    cost = np.full((ng, np_), BIG, dtype=float)
    for i, e in enumerate(gt_edges):
        tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
        if tip_pt is None:
            continue
        for j, (ps, pt, _) in enumerate(pred_pts):
            dt = float(np.linalg.norm(pt - tip_pt))
            if dt > tip_tol:
                continue
            ds = 1e9
            if src_box:
                ds = min(ds, _point_to_bbox_dist(ps, src_box))
            if src_pt is not None:
                ds = min(ds, float(np.linalg.norm(ps - src_pt)))
            if ds <= src_tol:
                cost[i, j] = dt + 0.5 * ds

    ri, ci = linear_sum_assignment(cost)
    matched_g, matched_p = set(), set()
    tp = dashed_tp = solid_tp = 0
    matched_ids = []
    for r, c in zip(ri, ci):
        if cost[r, c] < BIG * 0.5:
            matched_g.add(r)
            matched_p.add(c)
            matched_ids.append(gt_edges[r]["id"])
            tp += 1
            if gt_edges[r].get("is_dashed"):
                dashed_tp += 1
            else:
                solid_tp += 1

    rev = 0
    for j, (ps, pt, _) in enumerate(pred_pts):
        if j in matched_p:
            continue
        for i, e in enumerate(gt_edges):
            if i in matched_g:
                continue
            tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
            if tip_pt is None:
                continue
            if float(np.linalg.norm(ps - tip_pt)) <= tip_tol:
                ds = 1e9
                if src_box:
                    ds = min(ds, _point_to_bbox_dist(pt, src_box))
                if src_pt is not None:
                    ds = min(ds, float(np.linalg.norm(pt - src_pt)))
                if ds <= src_tol:
                    rev += 1
                    break

    return dict(pred=np_, tp=tp, rev=rev, fp=np_ - tp - rev, dashed_tp=dashed_tp, solid_tp=solid_tp, matched_ids=matched_ids)


def _run_cv_baselines_on_dropped(png_path: Path, dropped_svg_path: Path) -> tuple[list[dict], list[dict]]:
    """Run Residual-HoughLinesP+Template and Residual-LSD+WidthFlare on a dropped BPMN SVG."""
    inputs = load_inputs(png_path, dropped_svg_path)
    scale = float(inputs.scale)
    dil_k = max(5, int(round(4.0 * scale)) | 1)
    explained = cv2.dilate(inputs.predicted_ink.astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)) > 0
    residual = (inputs.ink & (~explained) & (~inputs.node_mask)).astype(np.uint8)
    residual_u8 = (residual * 255).astype(np.uint8)

    min_len = max(16.0, 10.0 * scale)
    attach_tol = max(20.0, 10.0 * scale)
    vb_x, vb_y = float(inputs.origin[0]), float(inputs.origin[1])

    def _to_svg_d(pts: np.ndarray) -> str:
        return " ".join(
            f"{'M' if i == 0 else 'L'} {float(x)/scale + vb_x:.2f} {float(y)/scale + vb_y:.2f}"
            for i, (x, y) in enumerate(pts)
        )

    hough_added, seen_h = [], set()
    lines = cv2.HoughLinesP(residual_u8, 1, np.pi / 180.0, threshold=max(16, int(round(10 * scale))),
                            minLineLength=int(round(min_len)), maxLineGap=max(6, int(round(4 * scale))))
    if lines is not None:
        segs = sorted([np.array([[x1, y1], [x2, y2]], float) for x1, y1, x2, y2 in lines.reshape(-1, 4)],
                      key=lambda s: float(np.linalg.norm(s[1] - s[0])), reverse=True)[:100]
        for seg in segs:
            route = SolidRoute(points=seg, dash_count=1, dash_length=max(8.0, 4.0 * scale),
                               pitch=max(8.0, 4.0 * scale), stroke_width=max(1.5, scale), novel_fraction=1.0, color=None)
            arrow = orient_route(route, inputs, orientation="template", extended_attachment=False)
            if arrow is None:
                continue
            pair = tuple(sorted((str(arrow.source_id), str(arrow.target_id))))
            if pair in seen_h or already_drawn(arrow, route, inputs, inputs.predicted_shafts):
                continue
            seen_h.add(pair)
            hough_added.append(dict(d=_to_svg_d(np.asarray(arrow.points, float)), is_solid=True))

    lsd_added, seen_l = [], set()
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lsd_lines = lsd.detect(residual_u8)[0]
    if lsd_lines is not None:
        segs = sorted([(math.hypot(x2 - x1, y2 - y1), np.array([[x1, y1], [x2, y2]], float))
                       for x1, y1, x2, y2 in lsd_lines.reshape(-1, 4) if math.hypot(x2 - x1, y2 - y1) >= min_len],
                      key=lambda t: t[0], reverse=True)[:100]
        rad = max(5, int(round(5.0 * scale)))
        for _, seg in segs:
            p0, p1 = seg[0], seg[1]
            n0, l0, _ = _nearest_svg_node(p0, inputs, attach_tol)
            n1, l1, _ = _nearest_svg_node(p1, inputs, attach_tol)
            if not n0 or not n1 or n0 == n1:
                continue
            pair = tuple(sorted((n0, n1)))
            if pair in seen_l:
                continue
            fl = _width_flare_orient(p0, p1, residual, radius=rad)
            if fl is None:
                continue
            tail, tip = fl
            if np.allclose(tail, p0):
                src_id, src_lbl, tgt_id, tgt_lbl = n0, l0, n1, l1
            else:
                src_id, src_lbl, tgt_id, tgt_lbl = n1, l1, n0, l0
            route = SolidRoute(points=np.vstack([tail, tip]), dash_count=1, dash_length=max(8.0, 4.0 * scale),
                               pitch=max(8.0, 4.0 * scale), stroke_width=max(1.5, scale), novel_fraction=1.0, color=None)
            arrow = DirectedRoute(src_lbl, tgt_lbl, [tail.tolist(), tip.tolist()], 1.0, {}, source_id=src_id, target_id=tgt_id)
            if already_drawn(arrow, route, inputs, inputs.predicted_shafts):
                continue
            seen_l.add(pair)
            lsd_added.append(dict(d=_to_svg_d(np.vstack([tail, tip])), is_solid=True))

    return hough_added, lsd_added


def _eval_one_bpmn(task):
    item, seed = task
    png_path = Path(item["png"])
    svg_path = Path(item["svg"])
    anno = json.loads(Path(item["anno"]).read_text(encoding="utf-8"))
    svg_bytes = svg_path.read_bytes()
    native_rgb = load_native_rgb(png_path)
    crossings = anno.get("crossings", [])

    out = dict(id=item["id"], gt_edges=len(anno["edges"]), dashed_edges=item["dashed_edges"], crossings=len(crossings))

    # --- Exp A: VTracer + Ours & CV-FlowVec + Ours ---
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for uname, gen_fn in [("vtracer", generate_vtracer_svg), ("cv_flowvec", generate_cv_flowvec_svg)]:
            up_svg = td_p / f"{uname}.svg"
            try:
                gen_fn(png_path, up_svg)
                _, rep = recover(png_path, up_svg, orientation="hybrid", extended_attachment=True, solid_recovery=True)
                sc = _match_against_bpmn_gt(rep.get("added", []), anno)
                mset = set(sc["matched_ids"])
                x_comp = sum(1 for a, b in crossings if a in mset and b in mset)
                out[f"expA_{uname}"] = dict(pred=sc["pred"], tp=sc["tp"], rev=sc["rev"], fp=sc["fp"],
                                            dashed_tp=sc["dashed_tp"], solid_tp=sc["solid_tp"], x_comp=x_comp)
            except Exception as exc:
                out[f"expA_{uname}"] = dict(pred=0, tp=0, rev=0, fp=0, dashed_tp=0, solid_tp=0, x_comp=0, err=str(exc)[:120])

    # --- Exp B1: Multi-level Direction-Audit OOD Stress Test (10%, 25%, 50%) ---
    vp_f, _ = extract_svg_directed_edges(svg_bytes)
    b1 = {}
    for frac in (0.10, 0.25, 0.50):
        rng = random.Random(seed + int(frac * 1000))
        root_c = ET.fromstring(svg_bytes)
        pairs = _collect_arrow_elems(root_c)
        n_arr = len(pairs)
        k = max(1, int(round(n_arr * frac))) if n_arr >= 2 else 0
        if k == 0:
            b1[frac] = dict(n_arr=n_arr, n_gt=0, ours=(0, 0, 0), flare=(0, 0, 0))
            continue
        chosen = set(rng.sample(range(n_arr), k))
        flipped_coords = []
        for idx, (_, el) in enumerate(pairs):
            if idx in chosen and _reverse_svg_element(el):
                mini = ET.Element("svg", viewBox=f"{vp_f[0]} {vp_f[1]} {vp_f[2]} {vp_f[3]}")
                mini.append(el)
                _, elist = extract_svg_directed_edges(ET.tostring(mini, encoding="utf-8"))
                if elist:
                    flipped_coords.append((np.asarray(elist[0][0], float), np.asarray(elist[0][1], float)))
        cb = ET.tostring(root_c, encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "c.svg"
            sp.write_bytes(cb)
            inp = load_inputs(png_path, sp)
            fl_flare = _width_flare_audit(ET.fromstring(cb), inp)
            fl_ours = audit_and_flip_directions(ET.fromstring(cb), inp, native_rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
        b1[frac] = dict(
            n_arr=n_arr,
            n_gt=len(flipped_coords),
            ours=_score_flips(fl_ours, flipped_coords),
            flare=_score_flips(fl_flare, flipped_coords),
        )
    out["expB1"] = b1

    # --- Exp B2: 25% Missing-Arrow Recovery Stress Test ---
    rng_d = random.Random(seed + 777)
    root_d = ET.fromstring(svg_bytes)
    pairs_d = _collect_arrow_elems(root_d)
    b2 = dict(gt_dropped=0)
    if len(pairs_d) >= 2:
        k_d = max(1, int(round(len(pairs_d) * 0.25)))
        drop_idx = set(rng_d.sample(range(len(pairs_d)), k_d))
        dropped_ids = set()
        for idx, (parent, el) in enumerate(pairs_d):
            if idx in drop_idx:
                if el.attrib.get("id"):
                    dropped_ids.add(el.attrib["id"])
                parent.remove(el)
        sub_anno = dict(nodes=anno["nodes"], edges=[e for e in anno["edges"] if e["id"] in dropped_ids])
        b2["gt_dropped"] = len(sub_anno["edges"])
        if b2["gt_dropped"] > 0:
            db = ET.tostring(root_d, encoding="utf-8")
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "d.svg"
                sp.write_bytes(db)
                # 1. Template-Only (baseline)
                _, rep_b = recover(png_path, sp, orientation="template", extended_attachment=False, solid_recovery=False)
                b2["template"] = _match_against_bpmn_gt(rep_b.get("added", []), sub_anno)
                # 2. Residual-HoughLinesP + Template & Residual-LSD + WidthFlare
                ha, la = _run_cv_baselines_on_dropped(png_path, sp)
                b2["hough"] = _match_against_bpmn_gt(ha, sub_anno)
                b2["lsd"] = _match_against_bpmn_gt(la, sub_anno)
                # 3. Ours Full
                _, rep_o = recover(png_path, sp, orientation="hybrid", extended_attachment=True, solid_recovery=True)
                b2["ours_full"] = _match_against_bpmn_gt(rep_o.get("added", []), sub_anno)
    out["expB2"] = b2
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path(r"D:\ICME\independent-validation-data\bpmn-vlm\prepared\manifest.json"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "bpmn-vlm-202-benchmark.json")
    args = p.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]
    t0 = time.perf_counter()
    tasks = [(it, 20261204 + i) for i, it in enumerate(items)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one_bpmn, tasks), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"  [{i:3d}/{len(tasks)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    gt_tot = sum(r["gt_edges"] for r in rows)
    dashed_tot = sum(r["dashed_edges"] for r in rows)
    cross_tot = sum(r["crossings"] for r in rows)

    # Aggregate Exp A
    expA = {}
    print(f"\n=== BPMN-VLM-{len(rows)} Exp A: Semantic-less Upstreams + Ours (GT={gt_tot}, Dashed={dashed_tot}, Cross={cross_tot}) ===")
    for uname in ("vtracer", "cv_flowvec"):
        pred = sum(r[f"expA_{uname}"]["pred"] for r in rows)
        tp = sum(r[f"expA_{uname}"]["tp"] for r in rows)
        rev = sum(r[f"expA_{uname}"]["rev"] for r in rows)
        fp = sum(r[f"expA_{uname}"]["fp"] for r in rows)
        dtp = sum(r[f"expA_{uname}"]["dashed_tp"] for r in rows)
        stp = sum(r[f"expA_{uname}"]["solid_tp"] for r in rows)
        xc = sum(r[f"expA_{uname}"]["x_comp"] for r in rows)
        prec = tp / max(pred, 1)
        rec = tp / max(gt_tot, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        expA[uname] = dict(pred=pred, tp=tp, rev=rev, fp=fp, dashed_tp=dtp, solid_tp=stp, x_comp=xc,
                           precision_pct=round(100 * prec, 2), recall_pct=round(100 * rec, 2), f1_pct=round(100 * f1, 2))
        print(
            f"  {uname:12s} + ours_full | Pred={pred:4d} TP={tp:4d} (dashed={dtp:3d}, solid={stp:4d}) "
            f"REV={rev:3d} FP={fp:3d} | P={prec*100:5.1f}% R={rec*100:5.1f}% F1={f1*100:5.1f}% | X-Comp={xc}/{cross_tot}"
        )

    # Aggregate Exp B1
    expB1 = {}
    print(f"\n=== BPMN-VLM-{len(rows)} Exp B1: Multi-Level Direction-Audit OOD Stress Test ===")
    for frac in (0.10, 0.25, 0.50):
        tot_arr = sum(r["expB1"][frac]["n_arr"] for r in rows)
        tot_gt = sum(r["expB1"][frac]["n_gt"] for r in rows)
        unfl = max(tot_arr - tot_gt, 1)
        lvl = dict(flip_rate_pct=int(frac * 100), total_arrows=tot_arr, gt_flipped=tot_gt, methods={})
        for mname, key in [("WidthFlare (Classical CV)", "flare"), ("ArrowheadNet Audit (Ours)", "ours")]:
            tp = sum(r["expB1"][frac][key][0] for r in rows)
            fp = sum(r["expB1"][frac][key][1] for r in rows)
            fn = sum(r["expB1"][frac][key][2] for r in rows)
            p_ = tp / max(tp + fp, 1)
            r_ = tp / max(tot_gt, 1)
            f1_ = 2 * p_ * r_ / max(p_ + r_, 1e-9)
            dmg = fp / unfl
            lvl["methods"][mname] = dict(tp=tp, fp=fp, fn=fn, precision_pct=round(100 * p_, 2),
                                         recall_pct=round(100 * r_, 2), f1_pct=round(100 * f1_, 2),
                                         unflipped_damage_pct=round(100 * dmg, 2))
            print(
                f"  Flip={int(frac*100):2d}% | {mname:26s} | TP={tp:4d} FP={fp:4d} / GT={tot_gt:4d} | "
                f"P={p_*100:5.1f}% R={r_*100:5.1f}% F1={f1_*100:5.1f}% | Dmg={dmg*100:5.2f}%"
            )
        expB1[f"{int(frac*100)}pct"] = lvl

    # Aggregate Exp B2
    expB2 = {"gt_dropped": sum(r["expB2"]["gt_dropped"] for r in rows), "methods": {}}
    print(f"\n=== BPMN-VLM-{len(rows)} Exp B2: 25% Missing-Arrow Recovery Stress Test (GT dropped={expB2['gt_dropped']}) ===")
    for mname, key in [
        ("Template-Only (baseline)", "template"),
        ("Residual-LSD + WidthFlare", "lsd"),
        ("Residual-HoughLinesP + Template", "hough"),
        ("Ours Full (+solid crossing)", "ours_full"),
    ]:
        pred = sum(r["expB2"].get(key, {}).get("pred", 0) for r in rows)
        tp = sum(r["expB2"].get(key, {}).get("tp", 0) for r in rows)
        rev = sum(r["expB2"].get(key, {}).get("rev", 0) for r in rows)
        fp = sum(r["expB2"].get(key, {}).get("fp", 0) for r in rows)
        dtp = sum(r["expB2"].get(key, {}).get("dashed_tp", 0) for r in rows)
        stp = sum(r["expB2"].get(key, {}).get("solid_tp", 0) for r in rows)
        p_ = tp / max(pred, 1)
        r_ = tp / max(expB2["gt_dropped"], 1)
        f1_ = 2 * p_ * r_ / max(p_ + r_, 1e-9)
        expB2["methods"][mname] = dict(pred=pred, tp=tp, rev=rev, fp=fp, dashed_tp=dtp, solid_tp=stp,
                                       precision_pct=round(100 * p_, 2), recall_pct=round(100 * r_, 2), f1_pct=round(100 * f1_, 2))
        print(
            f"  {mname:32s} | Pred={pred:4d} TP={tp:4d} (d={dtp:3d}, s={stp:3d}) REV={rev:3d} | "
            f"P={p_*100:5.1f}% R={r_*100:5.1f}% F1={f1_*100:5.1f}%"
        )

    payload = dict(
        dataset="pritamdeka/BPMN-VLM (all 202 industrial BPMN diagrams, zero-shot OOD)",
        n_diagrams=len(rows),
        gt_edges=gt_tot,
        dashed_edges=dashed_tot,
        crossings=cross_tot,
        elapsed_sec=round(time.perf_counter() - t0, 1),
        expA_semanticless_upstreams=expA,
        expB1_direction_audit_stress=expB1,
        expB2_missing_arrow_recovery=expB2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nSaved BPMN-VLM-202 benchmark report to", args.out)


if __name__ == "__main__":
    main()
