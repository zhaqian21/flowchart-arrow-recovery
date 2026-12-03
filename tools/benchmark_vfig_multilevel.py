"""Opt 5A: Multi-level (10%, 25%, 50%) OOD Direction-Audit stress test on VFIG-Bench-100.

Compares 3 zero-shot direction-auditing methods on 100 real arXiv scientific figures
(QijiaHe/VFIG-Bench) across 3 corruption rates (10%, 25%, 50% randomly flipped arrows):
  1. Classical WidthFlare Heuristic (local ink-mass asymmetry at arrow endpoints)
  2. Classical Geometric Template Matcher (oriented triangle correlation)
  3. ArrowheadNet Direction Audit (Ours, zero-shot 204.7 KB multi-offset CNN)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from benchmark_vfig_ood import _collect_arrow_elems
from evaluate_full_graph import extract_svg_directed_edges
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import _reverse_svg_element, audit_and_flip_directions
from recovery_inputs import _sample, _shape_path, load_inputs
import svgelements as se


def _width_flare_audit(root: ET.Element, inputs) -> list[dict]:
    """Classical CV baseline: flip marker-end element if tail end has >=1.5x more local ink."""
    h, w = inputs.ink.shape
    scale = float(inputs.scale)
    rad = max(5, int(round(5.0 * scale)))
    x0, y0 = inputs.origin
    flips = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag not in ("path", "line", "polyline"):
            continue
        me = (elem.attrib.get("marker-end") or "").strip().lower()
        st = (elem.attrib.get("style") or "").lower()
        if not ((me and me != "none") or ("marker-end:" in st and "marker-end:none" not in st.replace(" ", ""))):
            continue
        path = _shape_path(elem)
        if not path:
            continue
        pts = _sample(path, se.Matrix(scale, 0, 0, scale, -x0 * scale, -y0 * scale))
        if pts is None or len(pts) < 2:
            continue

        def _mass(pt):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            a0, a1 = max(0, cx - rad), min(w, cx + rad + 1)
            b0, b1 = max(0, cy - rad), min(h, cy + rad + 1)
            return float(inputs.ink[b0:b1, a0:a1].sum())

        m_tail, m_head = _mass(pts[0]), _mass(pts[-1])
        if m_tail >= 1.50 * max(m_head, 4.0):
            flips.append(dict(
                old_source_svg=[(float(pts[0][0]) / scale) + x0, (float(pts[0][1]) / scale) + y0],
                old_target_svg=[(float(pts[-1][0]) / scale) + x0, (float(pts[-1][1]) / scale) + y0],
            ))
    return flips


def _score_flips(flips, flipped_coords):
    matched = set()
    tp = fp = 0
    for fl in flips:
        osrc = np.asarray(fl["old_source_svg"], float)
        otgt = np.asarray(fl["old_target_svg"], float)
        hit = None
        for gi, (gs, gt) in enumerate(flipped_coords):
            if gi in matched:
                continue
            if np.linalg.norm(osrc - gs) <= 6.0 and np.linalg.norm(otgt - gt) <= 6.0:
                hit = gi
                break
        if hit is not None:
            matched.add(hit)
            tp += 1
        else:
            fp += 1
    return tp, fp, len(flipped_coords) - len(matched)


def _eval_one(task):
    item, seed, flip_fracs = task
    svg_bytes = Path(item["svg"]).read_bytes()
    png_path = Path(item["png"])
    native_rgb = load_native_rgb(png_path)
    vp_f, _ = extract_svg_directed_edges(svg_bytes)

    res = {}
    for frac in flip_fracs:
        rng = random.Random(seed + int(frac * 1000))
        root_c = ET.fromstring(svg_bytes)
        pairs = _collect_arrow_elems(root_c)
        n_arr = len(pairs)
        if n_arr < 2:
            res[frac] = dict(n_arr=n_arr, n_gt=0, ours=(0, 0, 0), flare=(0, 0, 0))
            continue
        k = max(1, int(round(n_arr * frac)))
        chosen = set(rng.sample(range(n_arr), k))
        flipped_coords = []
        for idx, (_, el) in enumerate(pairs):
            if idx in chosen and _reverse_svg_element(el):
                mini = ET.Element("svg", viewBox=f"{vp_f[0]} {vp_f[1]} {vp_f[2]} {vp_f[3]}")
                mini.append(el)
                _, elist = extract_svg_directed_edges(ET.tostring(mini, encoding="utf-8"))
                if elist:
                    flipped_coords.append((np.asarray(elist[0][0], float), np.asarray(elist[0][1], float)))
        if not flipped_coords:
            res[frac] = dict(n_arr=n_arr, n_gt=0, ours=(0, 0, 0), flare=(0, 0, 0))
            continue
        cb = ET.tostring(root_c, encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "c.svg"
            sp.write_bytes(cb)
            inp = load_inputs(png_path, sp)
            fl_flare = _width_flare_audit(ET.fromstring(cb), inp)
            fl_ours = audit_and_flip_directions(ET.fromstring(cb), inp, native_rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
        res[frac] = dict(
            n_arr=n_arr,
            n_gt=len(flipped_coords),
            ours=_score_flips(fl_ours, flipped_coords),
            flare=_score_flips(fl_flare, flipped_coords),
        )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path(r"D:\ICME\independent-validation-data\vfig-bench\vfig100\vfig100-manifest.json"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "vfig-bench-multilevel-stress.json")
    args = p.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    fracs = [0.10, 0.25, 0.50]
    tasks = [(it, 20261203 + i, fracs) for i, it in enumerate(items)]
    t0 = time.perf_counter()
    all_res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_eval_one, tasks):
            all_res.append(r)

    report = {"dataset": "VFIG-Bench-100 (real arXiv scientific figures)", "elapsed_sec": round(time.perf_counter() - t0, 1), "levels": {}}
    print(f"\n=== Opt 5A: VFIG-Bench-100 Multi-Level OOD Stress Test ({len(items)} arXiv figures, {time.perf_counter()-t0:.1f}s) ===")
    for frac in fracs:
        tot_arr = sum(r[frac]["n_arr"] for r in all_res)
        tot_gt = sum(r[frac]["n_gt"] for r in all_res)
        unflipped = max(tot_arr - tot_gt, 1)
        lvl = {"flip_rate_pct": int(frac * 100), "total_arrows": tot_arr, "gt_flipped": tot_gt, "methods": {}}
        for mname, key in [("WidthFlare (Classical CV)", "flare"), ("ArrowheadNet Audit (Ours)", "ours")]:
            tp = sum(r[frac][key][0] for r in all_res)
            fp = sum(r[frac][key][1] for r in all_res)
            fn = sum(r[frac][key][2] for r in all_res)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tot_gt, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            dmg = fp / unflipped
            lvl["methods"][mname] = dict(
                tp=tp, fp=fp, fn=fn,
                precision_pct=round(100 * prec, 2),
                recall_pct=round(100 * rec, 2),
                f1_pct=round(100 * f1, 2),
                unflipped_damage_pct=round(100 * dmg, 2),
            )
            print(
                f"  Flip={int(frac*100):2d}% | {mname:26s} | TP={tp:3d} FP={fp:3d} / GT={tot_gt:3d} | "
                f"P={prec*100:5.1f}% R={rec*100:5.1f}% F1={f1*100:5.1f}% | Unflipped Dmg={dmg*100:5.2f}%"
            )
        report["levels"][f"{int(frac*100)}pct"] = lvl

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved multi-level stress report to", args.out)


if __name__ == "__main__":
    main()
