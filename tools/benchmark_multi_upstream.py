"""Model-agnostic multi-upstream benchmark on the 60 untouched reserve diagrams.

Runs our frozen recovery pipeline (baseline template vs +hybrid vs +solid) on top of:
  - VTracer (open-source color spline vectorizer)
  - CV-FlowVec (classical OpenCV contour + LSD line vectorizer)
and evaluates pixel-level spatial ground-truth TP / Precision against reserve-annotations/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recover_arrows import recover
from upstream_baselines import generate_cv_flowvec_svg, generate_vtracer_svg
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


def _run_one(task):
    upstream_name, sample_id, group, sha, png_path, cfg_name, cfg_kwargs = task
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        svg_path = Path(td) / "upstream.svg"
        try:
            if upstream_name == "vtracer":
                generate_vtracer_svg(Path(png_path), svg_path)
            elif upstream_name == "cv_flowvec":
                generate_cv_flowvec_svg(Path(png_path), svg_path)
            else:
                raise ValueError(f"Unknown upstream: {upstream_name}")
            svg_bytes = svg_path.read_bytes()
            vp = _svg_viewport(svg_bytes)
            _, report = recover(Path(png_path), svg_path, **cfg_kwargs)
            return dict(
                upstream=upstream_name,
                sample_id=sample_id,
                group=group,
                sha=sha,
                config=cfg_name,
                status="ok",
                viewport=list(vp),
                elapsed=round(time.perf_counter() - t0, 3),
                added_count=len(report["added"]),
                added=report["added"],
            )
        except Exception as exc:
            return dict(
                upstream=upstream_name,
                sample_id=sample_id,
                group=group,
                sha=sha,
                config=cfg_name,
                status=f"error: {type(exc).__name__}: {exc}",
                viewport=None,
                elapsed=round(time.perf_counter() - t0, 3),
                added_count=0,
                added=[],
            )


def _score_spatial(rows, annos, size_by_sha, *, tip_tol_px=32.0, src_tol_px=45.0):
    tp, rev, fp = 0, 0, 0
    dashed_tp, solid_tp = 0, 0
    for r in rows:
        if r["status"] != "ok" or not r["viewport"]:
            continue
        sha = r["sha"]
        anno = annos.get(sha)
        nsz = size_by_sha.get(sha)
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
                    solid_tp += 1
                else:
                    dashed_tp += 1
            elif best_rev is not None:
                rev += 1
            else:
                fp += 1
    tot = tp + rev + fp
    return dict(total=tot, TP=tp, dashed_TP=dashed_tp, solid_TP=solid_tp, REV=rev, FP=fp,
                precision=round(tp / max(tot, 1), 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "reserve-multi-upstream.json")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rescore", type=Path, help="Reuse the saved per-document outputs from a benchmark JSON")
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == "reserve"]

    from PIL import Image
    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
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

    cached = None
    if args.rescore:
        cached = json.loads(args.rescore.read_text(encoding="utf-8"))["results"]
        expected = {d["image_sha256"] for d in samples}
        if expected - size_by_sha.keys() or expected - annos.keys():
            raise ValueError("Missing reserve images or annotations")
    all_results = []
    summary = {}
    for upstream in ["vtracer", "cv_flowvec"]:
        summary[upstream] = {}
        for cfg_name, cfg_kwargs in CONFIGS.items():
            t0 = time.perf_counter()
            if cached is not None:
                rows = [r for r in cached if r["upstream"] == upstream and r["config"] == cfg_name]
                if len(rows) != len(samples) or {r["sha"] for r in rows} != expected:
                    raise ValueError(f"Missing or duplicate records for {upstream} {cfg_name}")
            else:
                tasks = [
                    (upstream, d["id"], d["group"], d["image_sha256"], png_by_sha[d["image_sha256"]], cfg_name, cfg_kwargs)
                    for d in samples
                    if d["image_sha256"] in png_by_sha
                ]
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    rows = list(ex.map(_run_one, tasks))
            all_results.extend(rows)
            ok = sum(1 for r in rows if r["status"] == "ok")
            med_t = float(np.median([r["elapsed"] for r in rows if r["status"] == "ok"])) if ok else 0.0
            sc = _score_spatial(rows, annos, size_by_sha)
            sc.update(ok=ok, total_docs=len(rows), median_sec=round(med_t, 2))
            summary[upstream][cfg_name] = sc
            print(
                f"[{upstream:10s} | {cfg_name:9s}] ok={ok}/{len(rows)} | total={sc['total']:3d} "
                f"TP={sc['TP']:3d} (dashed={sc['dashed_TP']:2d}, solid={sc['solid_TP']:2d}) "
                f"REV={sc['REV']:2d} FP={sc['FP']:2d} | Spatial Prec={sc['precision']*100:5.1f}% | "
                f"med={med_t:.2f}s ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, results=all_results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved multi-upstream benchmark to", args.out)


if __name__ == "__main__":
    main()
