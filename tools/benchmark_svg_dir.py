"""Run frozen recovery (baseline / hybrid / ours_full) + spatial GT scoring on any upstream SVG folder."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recover_arrows import recover
from evaluate_spatial_gt import _parse_svg_path_points, _svg_viewport, _edge_tip_and_boxes, _point_to_bbox_dist
from recovery_arrowhead_net import fit_native_transform


CONFIGS = {
    "baseline": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                     orientation="template", extended_attachment=False, solid_recovery=False),
    "hybrid": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                   orientation="hybrid", extended_attachment=False, solid_recovery=False),
    "ours_full": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                      orientation="hybrid", extended_attachment=True, solid_recovery=True),
}


def _eval_one(task):
    sid, grp, sha, png_p, svg_p, cfg_name, cfg_kwargs = task
    t0 = time.perf_counter()
    try:
        vp = _svg_viewport(Path(svg_p).read_bytes())
        _, rep = recover(Path(png_p), Path(svg_p), **cfg_kwargs)
        return dict(sample_id=sid, group=grp, sha=sha, config=cfg_name, status="ok",
                    viewport=list(vp), elapsed=round(time.perf_counter() - t0, 3),
                    added_count=len(rep["added"]), added=rep["added"])
    except Exception as exc:
        return dict(sample_id=sid, group=grp, sha=sha, config=cfg_name,
                    status=f"error: {type(exc).__name__}: {exc}", viewport=None,
                    elapsed=round(time.perf_counter() - t0, 3), added_count=0, added=[])


def score_spatial(rows, annos, size_by_sha, tip_tol_px=32.0, src_tol_px=45.0):
    tp, rev, fp, d_tp, s_tp = 0, 0, 0, 0, 0
    for r in rows:
        if r["status"] != "ok" or not r["viewport"]:
            continue
        anno = annos.get(r["sha"])
        nsz = size_by_sha.get(r["sha"])
        if not anno or not nsz:
            continue
        x0, y0, vw, vh = r["viewport"]
        scale = 2.0
        aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
        factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))
        nodes_by_id = {n["id"]: n for n in anno.get("nodes", [])}
        for a in r["added"]:
            svg_pts = _parse_svg_path_points(a["d"])
            if len(svg_pts) < 2:
                continue
            ana_pts = np.column_stack([(svg_pts[:, 0] - x0) * scale, (svg_pts[:, 1] - y0) * scale])
            nat_pts = (ana_pts - offset) / factor
            p_src, p_tgt = nat_pts[0], nat_pts[-1]
            best_fwd, best_rev = None, None
            for e in anno.get("edges", []):
                tip_pt, src_pt, src_box, tgt_box = _edge_tip_and_boxes(e, nodes_by_id)
                if tip_pt is None:
                    continue
                d_tip_fwd = float(np.linalg.norm(p_tgt - tip_pt))
                d_tip_rev = float(np.linalg.norm(p_src - tip_pt))
                d_src_fwd = 1e9
                if src_box:
                    d_src_fwd = min(d_src_fwd, _point_to_bbox_dist(p_src, src_box))
                if src_pt is not None:
                    d_src_fwd = min(d_src_fwd, float(np.linalg.norm(p_src - src_pt)))
                if d_tip_fwd <= tip_tol_px and d_src_fwd <= src_tol_px:
                    best_fwd = e
                    break
                if d_tip_rev <= tip_tol_px:
                    d_src_rev = 1e9
                    if src_box:
                        d_src_rev = min(d_src_rev, _point_to_bbox_dist(p_tgt, src_box))
                    if src_pt is not None:
                        d_src_rev = min(d_src_rev, float(np.linalg.norm(p_tgt - src_pt)))
                    if d_src_rev <= src_tol_px:
                        best_rev = e
            if best_fwd is not None:
                tp += 1
                if a.get("is_solid"):
                    s_tp += 1
                else:
                    d_tp += 1
            elif best_rev is not None:
                rev += 1
            else:
                fp += 1
    tot = tp + rev + fp
    return dict(total=tot, TP=tp, dashed_TP=d_tp, solid_TP=s_tp, REV=rev, FP=fp,
                precision=round(tp / max(tot, 1), 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--svg-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--batch", choices=["primary", "reserve"], default="reserve")
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == args.batch]

    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                png_by_sha[h] = str(fp)
                with Image.open(fp) as im:
                    size_by_sha[h] = im.size

    anno_dir = args.repo / ("experiments/independent-annotations" if args.batch == "primary" else "experiments/reserve-annotations")
    annos = {}
    for root, _, fs in os.walk(anno_dir):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    valid_items = []
    for d in samples:
        sha = d["image_sha256"]
        svg_p = args.svg_dir / sha / "result.svg"
        if sha in png_by_sha and svg_p.exists():
            valid_items.append((d["id"], d["group"], sha, png_by_sha[sha], str(svg_p)))
    print(f"[{args.name}] Loaded {len(valid_items)}/{len(samples)} valid SVGs.", flush=True)

    summary, all_rows = {}, []
    for cfg_name, cfg_kwargs in CONFIGS.items():
        t0 = time.perf_counter()
        tasks = [(sid, grp, sha, pp, sp, cfg_name, cfg_kwargs) for sid, grp, sha, pp, sp in valid_items]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_eval_one, tasks))
        all_rows.extend(rows)
        ok = sum(1 for r in rows if r["status"] == "ok")
        sc = score_spatial(rows, annos, size_by_sha)
        sc.update(ok=ok, valid_svgs=len(valid_items), total_docs=len(samples))
        summary[cfg_name] = sc
        print(
            f"[{args.name:12s} | {cfg_name:9s}] ok={ok}/{len(valid_items)} | total={sc['total']:3d} "
            f"TP={sc['TP']:3d} (d={sc['dashed_TP']:2d}, s={sc['solid_TP']:2d}) REV={sc['REV']:2d} FP={sc['FP']:2d} | "
            f"Spatial Prec={sc['precision']*100:5.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(name=args.name, summary=summary, results=all_rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved results to", args.out, flush=True)


if __name__ == "__main__":
    main()
