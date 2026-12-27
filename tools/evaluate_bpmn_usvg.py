"""BPMN-VLM-202 Exp C: Real Upstream Unlimited-SVG Post-Processing Benchmark (4,686 GT edges).

Evaluates 6 methods on Unlimited-SVG outputs for all 202 industrial BPMN-VLM diagrams
using 1-to-1 Hungarian bipartite matching against exact BPMN DI pixel ground truth
(plus Paired Bootstrap 95% CI and Wilcoxon signed-rank test):
  1. Unlimited-SVG (Raw)
  2. + Residual-LSD + WidthFlare (Classical CV)
  3. + Residual-HoughLinesP + Template (Classical CV)
  4. + Template-Only (baseline)
  5. + Ours Full (+solid crossing, add only)
  6. + Ours Full + DirAudit (Final)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from benchmark_bpmn_vlm import _run_cv_baselines_on_dropped
from evaluate_full_graph import extract_svg_directed_edges
from evaluate_spatial_gt import _edge_tip_and_boxes, _parse_svg_path_points, _point_to_bbox_dist
from recover_arrows import recover
from recovery_arrowhead_net import fit_native_transform, load_native_rgb
from recovery_direction_audit import audit_and_flip_directions
from recovery_inputs import load_inputs


def _score_svg_against_bpmn_gt(
    vp,
    raw_edges_svg: list,
    added_list: list[dict],
    anno: dict,
    *,
    tip_tol: float = 28.0,
    src_tol: float = 40.0,
) -> dict:
    """Map SVG edges (raw + added) back to native BPMN PNG pixels and run 1-to-1 Hungarian matching."""
    gt_edges = anno["edges"]
    nodes_by_id = {n["id"]: n for n in anno["nodes"]}
    nsz = tuple(anno["size_px"])
    crossings = anno.get("crossings", [])

    x0, y0, vw, vh = vp
    scale = 2.0
    aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
    factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))

    def _svg_to_nat(pt_svg):
        ana = np.array([(pt_svg[0] - x0) * scale, (pt_svg[1] - y0) * scale], dtype=float)
        return (ana - offset) / factor

    pred_nat = [(_svg_to_nat(s), _svg_to_nat(t)) for s, t in raw_edges_svg]
    for a in added_list:
        pts = _parse_svg_path_points(a["d"])
        if len(pts) >= 2:
            pred_nat.append((_svg_to_nat(pts[0]), _svg_to_nat(pts[-1])))

    ng, np_ = len(gt_edges), len(pred_nat)
    if ng == 0 or np_ == 0:
        return dict(gt=ng, pred=np_, tp=0, rev=0, x_tot=len(crossings), x_comp=0, x_ehit=0)

    BIG = 1e6
    cost = np.full((ng, np_), BIG, dtype=float)
    for i, e in enumerate(gt_edges):
        tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
        if tip_pt is None:
            continue
        for j, (ps, pt) in enumerate(pred_nat):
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
    matched_ids = set()
    tp = 0
    for r, c in zip(ri, ci):
        if cost[r, c] < BIG * 0.5:
            matched_g.add(r)
            matched_p.add(c)
            matched_ids.add(gt_edges[r]["id"])
            tp += 1

    rev = 0
    for j, (ps, pt) in enumerate(pred_nat):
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

    x_comp = sum(1 for ea, eb in crossings if ea in matched_ids and eb in matched_ids)
    x_ehit = sum(int(ea in matched_ids) + int(eb in matched_ids) for ea, eb in crossings)
    return dict(gt=ng, pred=np_, tp=tp, rev=rev, x_tot=len(crossings), x_comp=x_comp, x_ehit=x_ehit)


def _eval_one(task):
    item, usvg_path = task
    anno = json.loads(Path(item["anno"]).read_text(encoding="utf-8"))
    if not usvg_path.exists():
        return dict(id=item["id"], valid=False, gt=len(anno["edges"]), x_tot=len(anno.get("crossings", [])))

    png_path = Path(item["png"])
    svg_bytes = usvg_path.read_bytes()
    vp, raw_edges = extract_svg_directed_edges(svg_bytes)
    sc_raw = _score_svg_against_bpmn_gt(vp, raw_edges, [], anno)

    # 1. Classical CV baselines (HoughLinesP + Template, LSD + WidthFlare)
    try:
        ha, la = _run_cv_baselines_on_dropped(png_path, usvg_path)
    except Exception:
        ha, la = [], []
    sc_hough = _score_svg_against_bpmn_gt(vp, raw_edges, ha, anno)
    sc_lsd = _score_svg_against_bpmn_gt(vp, raw_edges, la, anno)

    # 2. Template-Only (baseline)
    try:
        _, rep_b = recover(png_path, usvg_path, orientation="template", extended_attachment=False, solid_recovery=False)
        add_b = rep_b.get("added", [])
    except Exception:
        add_b = []
    sc_base = _score_svg_against_bpmn_gt(vp, raw_edges, add_b, anno)

    # 3. Ours Full (add only)
    try:
        _, rep_f = recover(png_path, usvg_path, orientation="hybrid", extended_attachment=True, solid_recovery=True)
        add_f = rep_f.get("added", [])
    except Exception:
        add_f = []
    sc_full = _score_svg_against_bpmn_gt(vp, raw_edges, add_f, anno)

    # 4. Ours Full + DirAudit
    flips_cnt = 0
    vp_a, aud_edges = vp, raw_edges
    try:
        root = ET.fromstring(svg_bytes)
        inp = load_inputs(png_path, usvg_path)
        rgb = load_native_rgb(png_path)
        flips = audit_and_flip_directions(root, inp, rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
        flips_cnt = len(flips)
        if flips_cnt > 0:
            vp_a, aud_edges = extract_svg_directed_edges(ET.tostring(root, encoding="utf-8"))
    except Exception:
        pass
    sc_audit = _score_svg_against_bpmn_gt(vp_a, aud_edges, add_f, anno)

    return dict(
        id=item["id"],
        split=item["split"],
        valid=True,
        flips=flips_cnt,
        added_full=len(add_f),
        raw=sc_raw,
        lsd=sc_lsd,
        hough=sc_hough,
        baseline=sc_base,
        ours_full=sc_full,
        ours_audit=sc_audit,
    )


def _agg(rows: list[dict], key: str) -> dict:
    gt = sum(r[key]["gt"] for r in rows)
    pred = sum(r[key]["pred"] for r in rows)
    tp = sum(r[key]["tp"] for r in rows)
    rev = sum(r[key]["rev"] for r in rows)
    xt = sum(r[key]["x_tot"] for r in rows)
    xc = sum(r[key]["x_comp"] for r in rows)
    xe = sum(r[key]["x_ehit"] for r in rows)
    p = tp / max(pred, 1)
    r = tp / max(gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return dict(
        valid_svgs=len(rows),
        gt_edges=gt,
        pred_edges=pred,
        TP=tp,
        REV=rev,
        precision_pct=round(100 * p, 2),
        recall_pct=round(100 * r, 2),
        f1_pct=round(100 * f1, 2),
        x_tot=xt,
        x_comp=xc,
        x_edge_recall_pct=round(100 * xe / max(2 * xt, 1), 2),
    )


def _paired_stats(rows: list[dict], ctrl: str, trt: str, n_boot: int = 10000) -> dict:
    tp_a = np.array([r[ctrl]["tp"] for r in rows], float)
    tp_b = np.array([r[trt]["tp"] for r in rows], float)
    d_tp = tp_b - tp_a
    rng = np.random.default_rng(20261204)
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    b_dtp = np.sum(d_tp[idx], axis=1)

    def micro_f1_pct(key):
        tp = np.array([r[key]["tp"] for r in rows])
        denom = np.array([r[key]["pred"] + r[key]["gt"] for r in rows])
        observed = 200.0 * tp.sum() / max(denom.sum(), 1)
        sampled = 200.0 * tp[idx].sum(axis=1) / np.maximum(denom[idx].sum(axis=1), 1)
        return observed, sampled

    f1_a, boot_a = micro_f1_pct(ctrl)
    f1_b, boot_b = micro_f1_pct(trt)
    nz = d_tp[d_tp != 0]
    wp = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) > 0 else 1.0
    n_imp = int(np.sum(d_tp > 0))
    n_hurt = int(np.sum(d_tp < 0))
    sp = float(stats.binomtest(n_imp, n_imp + n_hurt, 0.5, alternative="greater").pvalue) if (n_imp + n_hurt) > 0 else 1.0
    return dict(
        delta_TP=int(np.sum(d_tp)),
        micro_delta_F1_pp=round(float(f1_b - f1_a), 3),
        boot95_micro_delta_F1_pp=np.percentile(boot_b - boot_a, [2.5, 97.5]).round(3).tolist(),
        boot95_delta_TP=[round(float(np.percentile(b_dtp, 2.5)), 1), round(float(np.percentile(b_dtp, 97.5)), 1)],
        wilcoxon_p=float(f"{wp:.3e}"),
        sign_p=float(f"{sp:.3e}"),
        win_tie_loss=[n_imp, int(np.sum(d_tp == 0)), n_hurt],
        damage_rate_pct=round(100.0 * n_hurt / max(len(rows), 1), 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path(r"D:\ICME\independent-validation-data\bpmn-vlm\prepared\manifest.json"))
    p.add_argument("--svg-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\usvg-bpmn202-svgs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "bpmn-vlm-202-usvg-expC.json")
    args = p.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = [(it, args.svg_dir / it["id"] / "result.svg") for it in items]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one, tasks), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"  [{i:3d}/{len(tasks)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    valid_rows = [r for r in rows if r["valid"]]
    methods = [
        ("Unlimited-SVG (Raw)", "raw"),
        ("+ Residual-LSD + WidthFlare", "lsd"),
        ("+ Residual-HoughLinesP + Template", "hough"),
        ("+ Template-Only (baseline)", "baseline"),
        ("+ Ours Full (add only)", "ours_full"),
        ("+ Ours Full + DirAudit (Final)", "ours_audit"),
    ]
    summary = {}
    print(f"\n=== BPMN-VLM-202 Exp C: Unlimited-SVG ({len(valid_rows)}/{len(rows)} valid SVGs) ===")
    for label, key in methods:
        sc = _agg(valid_rows, key)
        summary[label] = sc
        print(
            f"  {label:36s} | TP={sc['TP']:4d} REV={sc['REV']:3d} | P={sc['precision_pct']:5.1f}% "
            f"R={sc['recall_pct']:5.1f}% F1={sc['f1_pct']:5.1f}% | X-Comp={sc['x_comp']:3d}/{sc['x_tot']:3d} "
            f"(X-EdgeR={sc['x_edge_recall_pct']:5.1f}%)"
        )

    sig = dict(
        ours_full_vs_raw=_paired_stats(valid_rows, "raw", "ours_full"),
        ours_audit_vs_raw=_paired_stats(valid_rows, "raw", "ours_audit"),
    )
    print("\nSignificance:", json.dumps(sig, indent=2))

    payload = dict(
        dataset="pritamdeka/BPMN-VLM (Unlimited-SVG Exp C)",
        valid_svgs=len(valid_rows),
        total_diagrams=len(rows),
        total_added_full=sum(r["added_full"] for r in valid_rows),
        total_flips=sum(r["flips"] for r in valid_rows),
        elapsed_sec=round(time.perf_counter() - t0, 1),
        summary=summary,
        significance=sig,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved Exp C report to", args.out)


if __name__ == "__main__":
    main()
