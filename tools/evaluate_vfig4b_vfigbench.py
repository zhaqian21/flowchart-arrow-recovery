"""Evaluate XunmeiLiu/VFIG-4B (Raw vs +ours_full vs +ours_full+dir_audit) on VFIG-Bench-60.

Uses 1-to-1 Hungarian bipartite directed-edge matching in normalized viewport space
against the ground-truth arXiv SVGs from QijiaHe/VFIG-Bench.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import extract_svg_directed_edges
from recover_arrows import recover
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import audit_and_flip_directions
from recovery_inputs import load_inputs


def _norm_edges(vp, edges):
    x0, y0, vw, vh = vp
    vw = max(float(vw), 1.0)
    vh = max(float(vh), 1.0)
    out = []
    for src, tgt in edges:
        s = np.array([(src[0] - x0) / vw, (src[1] - y0) / vh], dtype=float)
        t = np.array([(tgt[0] - x0) / vw, (tgt[1] - y0) / vh], dtype=float)
        out.append((s, t))
    return out


def _match_edges(gt_norm, pred_norm, tol=0.06):
    """1-to-1 Hungarian matching in normalized [0,1]x[0,1] canvas coordinates."""
    ng, np_ = len(gt_norm), len(pred_norm)
    if ng == 0 or np_ == 0:
        return 0, 0
    BIG = 1e6
    cost = np.full((ng, np_), BIG, dtype=float)
    for i, (gs, gt) in enumerate(gt_norm):
        for j, (ps, pt) in enumerate(pred_norm):
            dt = float(np.linalg.norm(pt - gt))
            ds = float(np.linalg.norm(ps - gs))
            if dt <= tol and ds <= tol * 1.5:
                cost[i, j] = dt + 0.5 * ds
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_g, matched_p = set(), set()
    tp = 0
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < BIG * 0.5:
            tp += 1
            matched_g.add(r)
            matched_p.add(c)
    rev = 0
    for j, (ps, pt) in enumerate(pred_norm):
        if j in matched_p:
            continue
        for i, (gs, gt) in enumerate(gt_norm):
            if i in matched_g:
                continue
            if float(np.linalg.norm(ps - gt)) <= tol and float(np.linalg.norm(pt - gs)) <= tol * 1.5:
                rev += 1
                break
    return tp, rev


def _process_one(task):
    item, pred_svg_path = task
    gt_bytes = Path(item["svg"]).read_bytes()
    png_path = Path(item["png"])
    vp_gt, gt_edges = extract_svg_directed_edges(gt_bytes)
    gt_norm = _norm_edges(vp_gt, gt_edges)

    if not pred_svg_path.exists():
        return dict(id=item["id"], valid=False, gt=len(gt_norm))

    raw_bytes = pred_svg_path.read_bytes()
    vp_raw, raw_edges = extract_svg_directed_edges(raw_bytes)
    raw_norm = _norm_edges(vp_raw, raw_edges)
    raw_tp, raw_rev = _match_edges(gt_norm, raw_norm)

    # 1. +ours_full (add only)
    add_norm = list(raw_norm)
    added_cnt = 0
    try:
        out_svg_bytes, rep = recover(
            png_path,
            pred_svg_path,
            orientation="hybrid",
            extended_attachment=True,
            solid_recovery=True,
        )
        added = rep.get("added", [])
        added_cnt = len(added)
        if added_cnt > 0:
            vp_a, edges_a = extract_svg_directed_edges(out_svg_bytes)
            add_norm = _norm_edges(vp_a, edges_a)
    except Exception:
        pass
    add_tp, add_rev = _match_edges(gt_norm, add_norm)

    # 2. +ours_full + dir_audit
    audit_norm = list(add_norm)
    flips_cnt = 0
    try:
        base_bytes = out_svg_bytes if added_cnt > 0 else raw_bytes
        root = ET.fromstring(base_bytes)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "in.svg"
            sp.write_bytes(base_bytes)
            inp = load_inputs(png_path, sp)
            rgb = load_native_rgb(png_path)
            flips = audit_and_flip_directions(root, inp, rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
            flips_cnt = len(flips)
            if flips_cnt > 0:
                vp_f, edges_f = extract_svg_directed_edges(ET.tostring(root, encoding="utf-8"))
                audit_norm = _norm_edges(vp_f, edges_f)
    except Exception:
        pass
    audit_tp, audit_rev = _match_edges(gt_norm, audit_norm)

    return dict(
        id=item["id"],
        valid=True,
        gt=len(gt_norm),
        raw_pred=len(raw_norm),
        raw_tp=raw_tp,
        raw_rev=raw_rev,
        added_cnt=added_cnt,
        add_pred=len(add_norm),
        add_tp=add_tp,
        add_rev=add_rev,
        flips_cnt=flips_cnt,
        audit_pred=len(audit_norm),
        audit_tp=audit_tp,
        audit_rev=audit_rev,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path(r"D:\ICME\independent-validation-data\vfig-bench\vfig100\vfig100-manifest.json"))
    p.add_argument("--pred-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\vfig4b-outputs\vfig4b-vfig60-svgs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "vfigbench60-vfig4b.json")
    args = p.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))[:60]
    tasks = [(it, args.pred_dir / it["id"] / "result.svg") for it in items]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_process_one, tasks):
            rows.append(r)

    valid_rows = [r for r in rows if r["valid"]]
    gt_tot = sum(r["gt"] for r in rows)

    def _agg(prefix):
        pred = sum(r[f"{prefix}_pred"] for r in valid_rows)
        tp = sum(r[f"{prefix}_tp"] for r in valid_rows)
        rev = sum(r[f"{prefix}_rev"] for r in valid_rows)
        prec = tp / max(pred, 1)
        rec = tp / max(gt_tot, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return dict(valid_svgs=len(valid_rows), gt_edges=gt_tot, pred_edges=pred, TP=tp, REV=rev,
                    precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4))

    res = {
        "VFIG-4B (Raw)": _agg("raw"),
        "VFIG-4B + ours_full (add only)": _agg("add"),
        "VFIG-4B + ours_full + dir_audit": _agg("audit"),
    }
    tot_added = sum(r["added_cnt"] for r in valid_rows)
    tot_flips = sum(r["flips_cnt"] for r in valid_rows)
    print(f"Evaluated VFIG-4B on VFIG-Bench-60 ({len(valid_rows)}/60 valid, {gt_tot} GT edges) in {time.perf_counter()-t0:.1f}s (added={tot_added}, flips={tot_flips}):")
    for k, v in res.items():
        print(f"  {k:36s} | Pred={v['pred_edges']:4d} TP={v['TP']:4d} REV={v['REV']:3d} P={v['precision']*100:5.1f}% R={v['recall']*100:5.1f}% F1={v['f1']*100:5.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"total_added": tot_added, "total_flips": tot_flips, "summary": res, "per_diagram": rows}, indent=2) + "\n", encoding="utf-8")
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
