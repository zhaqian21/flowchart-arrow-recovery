"""Zero-shot OOD evaluation on VFIG-Bench (real arXiv scientific figures, He et al. 2026).

Builds a deterministic 100-figure subset (VFIG-Bench-100) from QijiaHe/VFIG-Bench
(real arXiv figures with 4..30 ground-truth directed arrows), renders native PNGs
via resvg, and runs two zero-shot OOD stress tests without any retraining or tuning:

  1. OOD Direction-Audit Stress Test: Randomly flips 25% of directed arrows in each
     GT SVG (by reversing path/line geometry while preserving marker-end) and evaluates
     whether our multi-offset ArrowheadNet direction audit accurately detects & repairs
     the flipped arrows without damaging unflipped arrows.
  2. OOD Missing-Arrow Recovery Stress Test: Removes 25% of directed arrows from each
     GT SVG and evaluates our full recovery pipeline (+ours_full) against the removed
     GT edges.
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

import numpy as np
from PIL import Image
import resvg_py

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import extract_svg_directed_edges
from recover_arrows import recover
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import audit_and_flip_directions, _reverse_svg_element


def _has_end_marker(elem: ET.Element) -> bool:
    me = (elem.attrib.get("marker-end") or "").strip().lower()
    if me and me != "none":
        return True
    st = (elem.attrib.get("style") or "").lower()
    return "marker-end:" in st and "marker-end:none" not in st.replace(" ", "")
from recovery_inputs import load_inputs


def _render_svg_to_png(svg_bytes: bytes, out_png: Path):
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_bytes.decode("utf-8", "replace"))
    out_png.write_bytes(png_bytes)


def _select_vfig100(svg_dir: Path, out_dir: Path, n_samples: int = 100, seed: int = 20261203, max_edges: int = 30) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "vfig100-manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    candidates = []
    for sp in sorted(svg_dir.glob("*.svg")):
        try:
            sb = sp.read_bytes()
            vp, edges = extract_svg_directed_edges(sb)
            ok_max = (max_edges <= 0) or (len(edges) <= max_edges)
            if len(edges) >= 4 and ok_max and vp[2] >= 100 and vp[3] >= 100:
                candidates.append((sp, len(edges), vp))
        except Exception:
            continue

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = []
    for sp, n_edges, vp in candidates:
        if len(selected) >= n_samples:
            break
        stem = sp.stem
        dst_svg = out_dir / f"{stem}.svg"
        dst_png = out_dir / f"{stem}.png"
        try:
            sb = sp.read_bytes()
            _render_svg_to_png(sb, dst_png)
            with Image.open(dst_png) as im:
                w, h = im.size
            if w < 100 or h < 100 or max(w, h) > 4096:
                dst_png.unlink(missing_ok=True)
                continue
            dst_svg.write_bytes(sb)
            selected.append(dict(
                id=stem,
                svg=str(dst_svg),
                png=str(dst_png),
                gt_edges=n_edges,
                width=w,
                height=h,
            ))
        except Exception:
            dst_png.unlink(missing_ok=True)
            continue

    manifest_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def _collect_arrow_elems(root: ET.Element) -> list[tuple[ET.Element, ET.Element]]:
    """Return list of (parent, elem) for all <path>/<line>/<polyline> elements with marker-end."""
    parent_map = {c: p for p in root.iter() for c in p}
    out = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag not in ("path", "line", "polyline"):
            continue
        if _has_end_marker(elem):
            p = parent_map.get(elem)
            if p is not None:
                out.append((p, elem))
    return out


def _eval_one_ood(task):
    item, seed, flip_frac, drop_frac = task
    rng = random.Random(seed)
    svg_bytes = Path(item["svg"]).read_bytes()
    png_path = Path(item["png"])

    # --- Task 1: Controlled Direction-Flip Stress Test ---
    root_flip = ET.fromstring(svg_bytes)
    arrow_pairs = _collect_arrow_elems(root_flip)
    n_arr = len(arrow_pairs)
    flip_tp = flip_fp = flip_fn = n_flipped_gt = 0
    if n_arr >= 2:
        k_flip = max(1, int(round(n_arr * flip_frac)))
        chosen_idx = set(rng.sample(range(n_arr), k_flip))
        flipped_ids = set()
        for idx, (_, elem) in enumerate(arrow_pairs):
            if idx in chosen_idx:
                eid = elem.attrib.get("id") or f"vfig_arr_{idx}"
                elem.attrib["id"] = eid
                if _reverse_svg_element(elem):
                    flipped_ids.add(eid)
            else:
                if "id" not in elem.attrib:
                    elem.attrib["id"] = f"vfig_arr_{idx}"
        n_flipped_gt = len(flipped_ids)
        if n_flipped_gt > 0:
            corrupted_bytes = ET.tostring(root_flip, encoding="utf-8")
            # Record reversed endpoint coordinates of flipped elements for exact TP/FP matching
            vp_f, _ = extract_svg_directed_edges(svg_bytes)
            flipped_coords = []
            for idx, (_, elem) in enumerate(arrow_pairs):
                if idx in chosen_idx:
                    mini = ET.Element("svg", viewBox=f"{vp_f[0]} {vp_f[1]} {vp_f[2]} {vp_f[3]}")
                    mini.append(elem)
                    _, elist = extract_svg_directed_edges(ET.tostring(mini, encoding="utf-8"))
                    if elist:
                        flipped_coords.append((np.asarray(elist[0][0], float), np.asarray(elist[0][1], float)))
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "corrupted.svg"
                sp.write_bytes(corrupted_bytes)
                inputs = load_inputs(png_path, sp)
                native_rgb = load_native_rgb(png_path)
                flips = audit_and_flip_directions(root_flip, inputs, native_rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
                matched_gt = set()
                for fl in flips:
                    osrc = np.asarray(fl["old_source_svg"], float)
                    otgt = np.asarray(fl["old_target_svg"], float)
                    hit = None
                    for gi, (gs, gt) in enumerate(flipped_coords):
                        if gi in matched_gt:
                            continue
                        if np.linalg.norm(osrc - gs) <= 6.0 and np.linalg.norm(otgt - gt) <= 6.0:
                            hit = gi
                            break
                    if hit is not None:
                        matched_gt.add(hit)
                        flip_tp += 1
                    else:
                        flip_fp += 1
                flip_fn = len(flipped_coords) - len(matched_gt)
                n_flipped_gt = len(flipped_coords)

    # --- Task 2: Controlled Missing-Arrow Drop Stress Test ---
    root_drop = ET.fromstring(svg_bytes)
    drop_pairs = _collect_arrow_elems(root_drop)
    n_dropped = drop_added = drop_tp = drop_rev = drop_fp = 0
    if len(drop_pairs) >= 2:
        k_drop = max(1, int(round(len(drop_pairs) * drop_frac)))
        drop_idx = set(rng.sample(range(len(drop_pairs)), k_drop))
        # Extract GT geometry of dropped elements before removing them
        dropped_gt_edges = []
        vp_gt, all_gt_edges = extract_svg_directed_edges(svg_bytes)
        for idx, (parent, elem) in enumerate(drop_pairs):
            if idx in drop_idx:
                # Extract single-element edge via mini SVG
                mini = ET.Element("svg", viewBox=f"{vp_gt[0]} {vp_gt[1]} {vp_gt[2]} {vp_gt[3]}")
                mini.append(elem)
                _, e_list = extract_svg_directed_edges(ET.tostring(mini, encoding="utf-8"))
                if e_list:
                    dropped_gt_edges.extend(e_list)
                parent.remove(elem)
        n_dropped = len(dropped_gt_edges)
        if n_dropped > 0:
            dropped_bytes = ET.tostring(root_drop, encoding="utf-8")
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "dropped.svg"
                sp.write_bytes(dropped_bytes)
                try:
                    _, rep = recover(
                        png_path,
                        sp,
                        orientation="hybrid",
                        extended_attachment=True,
                        solid_recovery=True,
                    )
                    added = rep.get("added", [])
                    drop_added = len(added)
                    # Match added edges in SVG coordinates against dropped_gt_edges
                    scale_tol = max(vp_gt[2], vp_gt[3]) * 0.045
                    tol = max(18.0, min(48.0, scale_tol))
                    for a in added:
                        nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", a["d"])]
                        if len(nums) < 4:
                            continue
                        p_src = np.array([nums[0], nums[1]], dtype=float)
                        p_tgt = np.array([nums[-2], nums[-1]], dtype=float)
                        hit_fwd = hit_rev = False
                        for ge in dropped_gt_edges:
                            g_src = np.asarray(ge[0], dtype=float)
                            g_tgt = np.asarray(ge[1], dtype=float)
                            if np.linalg.norm(p_tgt - g_tgt) <= tol and np.linalg.norm(p_src - g_src) <= tol * 1.5:
                                hit_fwd = True
                                break
                            if np.linalg.norm(p_src - g_tgt) <= tol and np.linalg.norm(p_tgt - g_src) <= tol * 1.5:
                                hit_rev = True
                        if hit_fwd:
                            drop_tp += 1
                        elif hit_rev:
                            drop_rev += 1
                        else:
                            drop_fp += 1
                except Exception:
                    pass

    return dict(
        id=item["id"],
        n_arrows=n_arr,
        n_flipped_gt=n_flipped_gt,
        flip_tp=flip_tp,
        flip_fp=flip_fp,
        flip_fn=flip_fn,
        n_dropped_gt=n_dropped,
        drop_added=drop_added,
        drop_tp=drop_tp,
        drop_rev=drop_rev,
        drop_fp=drop_fp,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--svg-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\vfig-bench\svgs"))
    p.add_argument("--work-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\vfig-bench\vfig100"))
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--max-edges", type=int, default=30)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "vfig-bench-100-ood.json")
    args = p.parse_args()

    t0 = time.perf_counter()
    items = _select_vfig100(args.svg_dir, args.work_dir, n_samples=args.n_samples, max_edges=args.max_edges)
    print(f"Prepared VFIG-Bench-{len(items)} ({sum(x['gt_edges'] for x in items)} GT directed edges) in {time.perf_counter()-t0:.1f}s.")

    tasks = [(it, 20261203 + i, 0.25, 0.25) for i, it in enumerate(items)]
    rows = []
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one_ood, tasks), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(tasks):
                print(f"  [{i:3d}/{len(tasks)}] elapsed={time.perf_counter()-t1:.1f}s")

    tot_arrows = sum(r["n_arrows"] for r in rows)
    tot_flipped = sum(r["n_flipped_gt"] for r in rows)
    ftp = sum(r["flip_tp"] for r in rows)
    ffp = sum(r["flip_fp"] for r in rows)
    ffn = sum(r["flip_fn"] for r in rows)
    unflipped = max(tot_arrows - tot_flipped, 1)
    f_prec = ftp / max(ftp + ffp, 1)
    f_rec = ftp / max(tot_flipped, 1)
    f_f1 = 2 * f_prec * f_rec / max(f_prec + f_rec, 1e-9)

    tot_dropped = sum(r["n_dropped_gt"] for r in rows)
    d_add = sum(r["drop_added"] for r in rows)
    d_tp = sum(r["drop_tp"] for r in rows)
    d_rev = sum(r["drop_rev"] for r in rows)
    d_fp = sum(r["drop_fp"] for r in rows)
    d_prec = d_tp / max(d_add, 1)
    d_rec = d_tp / max(tot_dropped, 1)

    summary = dict(
        dataset="QijiaHe/VFIG-Bench (real arXiv scientific figures)",
        n_diagrams=len(rows),
        total_marker_arrows=tot_arrows,
        direction_audit_ood=dict(
            gt_flipped=tot_flipped,
            tp=ftp,
            fp=ffp,
            fn=ffn,
            precision_pct=round(100.0 * f_prec, 2),
            recall_pct=round(100.0 * f_rec, 2),
            f1_pct=round(100.0 * f_f1, 2),
            unflipped_damage_rate_pct=round(100.0 * ffp / unflipped, 2),
        ),
        missing_arrow_recovery_ood=dict(
            gt_dropped=tot_dropped,
            added=d_add,
            tp=d_tp,
            rev=d_rev,
            fp=d_fp,
            precision_pct=round(100.0 * d_prec, 2),
            recall_pct=round(100.0 * d_rec, 2),
        ),
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )

    print("\n=== VFIG-Bench-100 Zero-Shot OOD Summary ===")
    print(json.dumps(summary, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "per_diagram": rows}, indent=2) + "\n", encoding="utf-8")
    print("Saved OOD report to", args.out)


if __name__ == "__main__":
    main()
