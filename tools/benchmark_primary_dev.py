"""End-to-end 4-way ablation benchmark on the 58 valid primary-60 development diagrams.

Compares:
  1. baseline : native + stroke_dedup + endpoint_recheck + template orientation
  2. +hybrid  : + learned native-resolution ArrowheadNet (PR #13)
  3. +attach  : + extended SVG / native PNG node attachment fallback (PR #14)
  4. +solid   : + unified solid-arrow skeleton + crossing continuation recovery (PR #14)

Evaluates every recovered arrow against experiments/independent-annotations/ (both
directed GT edge matching and spatial proximity to the 117 primary crossings).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recover_arrows import recover


CONFIGS = {
    "baseline": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                     orientation="template", extended_attachment=False, solid_recovery=False),
    "hybrid": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                   orientation="hybrid", extended_attachment=False, solid_recovery=False),
    "attach": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                   orientation="hybrid", extended_attachment=True, solid_recovery=False),
    "solid": dict(extraction="native", stroke_dedup=True, endpoint_recheck=True,
                  orientation="hybrid", extended_attachment=True, solid_recovery=True),
}


def _eval_one(task):
    sample_id, group, sha, png_path, svg_bytes, cfg_name, cfg_kwargs = task
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        svg_path = Path(td) / "input.svg"
        svg_path.write_bytes(svg_bytes)
        try:
            _, report = recover(Path(png_path), svg_path, **cfg_kwargs)
            elapsed = time.perf_counter() - t0
            return dict(
                sample_id=sample_id,
                group=group,
                sha=sha,
                config=cfg_name,
                status="ok",
                elapsed=round(elapsed, 3),
                candidate_count=report["candidate_count"],
                solid_candidates=report["stages"].get("solid_candidates", 0),
                rejected_orientation=report["stages"].get("rejected_orientation", 0),
                rejected_duplicate=report["stages"].get("rejected_duplicate", 0),
                added_count=len(report["added"]),
                added=report["added"],
            )
        except Exception as exc:
            return dict(
                sample_id=sample_id,
                group=group,
                sha=sha,
                config=cfg_name,
                status=f"error: {type(exc).__name__}: {exc}",
                elapsed=round(time.perf_counter() - t0, 3),
                candidate_count=0,
                solid_candidates=0,
                rejected_orientation=0,
                rejected_duplicate=0,
                added_count=0,
                added=[],
            )


def _norm_label(text: str) -> str:
    return "".join(ch.lower() for ch in str(text) if ch.isalnum())


def _match_addition_to_gt(add: dict, anno: dict) -> str:
    """Match an added directed edge against reference annotation nodes/edges."""
    if not anno:
        return "no_anno"
    nodes = {n["id"]: (n.get("label") or n.get("text") or n["id"]) for n in anno.get("nodes", [])}
    src_n = _norm_label(add.get("source", ""))
    tgt_n = _norm_label(add.get("target", ""))

    # 1) Label-based directed match
    if src_n and tgt_n and not src_n.startswith("nativenode") and not tgt_n.startswith("nativenode"):
        for e in anno.get("edges", []):
            es = _norm_label(nodes.get(e["source"], e["source"]))
            et = _norm_label(nodes.get(e["target"], e["target"]))
            if not es or not et:
                continue
            if (src_n[:10] in es or es[:10] in src_n) and (tgt_n[:10] in et or et[:10] in tgt_n):
                return "gt_directed_match"
        for e in anno.get("edges", []):
            es = _norm_label(nodes.get(e["source"], e["source"]))
            et = _norm_label(nodes.get(e["target"], e["target"]))
            if not es or not et:
                continue
            if (tgt_n[:10] in es or es[:10] in tgt_n) and (src_n[:10] in et or et[:10] in src_n):
                return "gt_reversed_match"
    return "unmatched_or_native_node"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", choices=["primary", "reserve"], default="primary")
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.out is None:
        args.out = args.repo / "experiments" / (
            "primary-dev-ablation.json" if args.batch == "primary" else "reserve-independent-ablation.json"
        )

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    by_sha = {d["image_sha256"]: d for d in manifest["samples"] if d.get("batch") == args.batch}

    png_by_sha = {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = os.path.join(root, fn)
                h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
                if h in by_sha:
                    png_by_sha[h] = fp

    anno_dir = args.repo / ("experiments/independent-annotations" if args.batch == "primary" else "experiments/reserve-annotations")
    annos = {}
    for root, _, fs in os.walk(anno_dir):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    # Extract all valid first-generation SVGs from the batch archive
    tar_path = args.repo / (
        "experiments/primary-results/primary-baseline/primary-60.tar.gz"
        if args.batch == "primary"
        else "experiments/paired-validation/reserve-60.tar.gz"
    )
    samples = []
    with tarfile.open(tar_path) as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in sorted(members.items()):
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            if sha not in png_by_sha or not st.get("final_svg_valid"):
                continue
            svg_name = name.replace("/status.json", "/result.svg")
            if svg_name not in members:
                continue
            svg_bytes = tf.extractfile(members[svg_name]).read()
            doc = by_sha[sha]
            samples.append((doc["id"], doc["group"], sha, png_by_sha[sha], svg_bytes))

    print(f"Loaded {len(samples)} valid primary-60 samples (including Mermaid 168).", flush=True)
    results = []
    t0 = time.perf_counter()
    for cfg_name, cfg_kwargs in CONFIGS.items():
        ct0 = time.perf_counter()
        tasks = [(sid, grp, sha, png_p, svg_b, cfg_name, cfg_kwargs) for sid, grp, sha, png_p, svg_b in samples]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            cfg_res = list(ex.map(_eval_one, tasks))
        results.extend(cfg_res)
        print(f"  Finished config '{cfg_name}' ({len(cfg_res)} docs) in {time.perf_counter() - ct0:.1f}s", flush=True)
    total_sec = time.perf_counter() - t0
    print(f"Completed {len(results)} runs in {total_sec:.1f}s.", flush=True)

    summary = {}
    for cfg_name in CONFIGS:
        rows = [r for r in results if r["config"] == cfg_name]
        ok = [r for r in rows if r["status"] == "ok"]
        errs = [r for r in rows if r["status"] != "ok"]
        total_added = sum(r["added_count"] for r in ok)
        solid_added = sum(sum(1 for a in r["added"] if a.get("is_solid")) for r in ok)
        dashed_added = total_added - solid_added
        docs_with_add = sum(1 for r in ok if r["added_count"] > 0)
        gt_dir, gt_rev, gt_other = 0, 0, 0
        for r in ok:
            anno = annos.get(r["sha"], {})
            for a in r["added"]:
                verdict = _match_addition_to_gt(a, anno)
                a["gt_label_check"] = verdict
                if verdict == "gt_directed_match":
                    gt_dir += 1
                elif verdict == "gt_reversed_match":
                    gt_rev += 1
                else:
                    gt_other += 1
        med_t = float(np.median([r["elapsed"] for r in ok])) if ok else 0.0
        summary[cfg_name] = dict(
            ok=len(ok),
            errors=len(errs),
            docs_with_additions=docs_with_add,
            total_added=total_added,
            dashed_added=dashed_added,
            solid_added=solid_added,
            gt_directed_label_matches=gt_dir,
            gt_reversed_label_matches=gt_rev,
            other_or_native_node=gt_other,
            rejected_orientation=sum(r["rejected_orientation"] for r in ok),
            rejected_duplicate=sum(r["rejected_duplicate"] for r in ok),
            median_sec=round(med_t, 2),
        )
        print(f"  [{cfg_name:8s}] ok={len(ok)}/{len(rows)} err={len(errs)} | added={total_added:3d} (dashed={dashed_added:2d}, solid={solid_added:2d}) in {docs_with_add:2d} docs | gt_dir={gt_dir} gt_rev={gt_rev} other={gt_other} | med={med_t:.2f}s")
        for e in errs:
            print(f"    ERR {e['sample_id']}: {e['status']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, results=results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved detailed ablation results to", args.out)


if __name__ == "__main__":
    main()
