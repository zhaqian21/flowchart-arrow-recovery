"""Evaluate Corrective Direction Audit (+ours_full + direction_audit) on full-graph P/R/F1 & crossings."""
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
import xml.etree.ElementTree as ET

from PIL import Image

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import extract_svg_directed_edges, score_full_graph_batch, _load_added_from_json
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import audit_and_flip_directions
from recovery_inputs import load_inputs


def _audit_one(task):
    sha, png_p, svg_bytes, flip_hi, flip_lo, min_margin = task
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "in.svg"
        sp.write_bytes(svg_bytes)
        root = ET.fromstring(svg_bytes)
        inputs = load_inputs(Path(png_p), sp)
        native_rgb = load_native_rgb(Path(png_p))
        flips = audit_and_flip_directions(root, inputs, native_rgb,
                                          flip_hi=flip_hi, flip_lo=flip_lo, min_margin=min_margin)
        out_bytes = ET.tostring(root, encoding="utf-8") if flips else svg_bytes
        return sha, extract_svg_directed_edges(out_bytes), flips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", choices=["primary", "reserve"], default="primary")
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--flip-hi", type=float, default=0.92)
    p.add_argument("--flip-lo", type=float, default=0.08)
    p.add_argument("--min-margin", type=float, default=0.80)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == args.batch]
    batch_shas = {d["image_sha256"] for d in samples}

    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in batch_shas:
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

    crossing_csv = args.repo / (
        "experiments/paired-validation/primary-crossings.csv"
        if args.batch == "primary"
        else "experiments/paired-validation/reserve-crossings.csv"
    )
    crossings_by_sid = {}
    with open(crossing_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crossings_by_sid.setdefault(r["sample_id"], []).append((r["edge_a"], r["edge_b"]))

    tar_path = args.repo / (
        "experiments/primary-results/primary-baseline/primary-60.tar.gz"
        if args.batch == "primary"
        else "experiments/paired-validation/reserve-60.tar.gz"
    )
    raw_bytes_by_sha = {}
    raw_edges = {}
    with tarfile.open(tar_path) as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha in batch_shas and svg_name in members and st.get("final_svg_valid"):
                sb = tf.extractfile(members[svg_name]).read()
                raw_bytes_by_sha[sha] = sb
                raw_edges[sha] = extract_svg_directed_edges(sb)

    t0 = time.perf_counter()
    tasks = [(sha, png_by_sha[sha], sb, args.flip_hi, args.flip_lo, args.min_margin)
             for sha, sb in raw_bytes_by_sha.items() if sha in png_by_sha]
    audited_edges = {}
    total_flips = 0
    docs_flipped = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sha, edges_tuple, flips in ex.map(_audit_one, tasks):
            audited_edges[sha] = edges_tuple
            if flips:
                total_flips += len(flips)
                docs_flipped += 1
    dt = time.perf_counter() - t0
    print(f"[{args.batch}] Audited {len(audited_edges)} SVGs in {dt:.1f}s: flipped {total_flips} arrows across {docs_flipped} docs.")

    ablation_json = args.repo / (
        "experiments/primary-dev-ablation.json"
        if args.batch == "primary"
        else "experiments/reserve-independent-ablation.json"
    )
    added_solid = _load_added_from_json(ablation_json, "solid")

    specs = [
        ("Unlimited-SVG (Raw)", raw_edges, {}),
        ("Unlimited-SVG + direction_audit", audited_edges, {}),
        ("Unlimited-SVG + ours_full (add only)", raw_edges, added_solid),
        ("Unlimited-SVG + ours_full + dir_audit", audited_edges, added_solid),
    ]
    print(f"{'Method':38s} | {'TP':4s} | {'REV':3s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'X-Comp':6s} | {'X-EdgeR':7s}")
    print("-" * 92)
    results = {}
    for name, emap, amap in specs:
        sc = score_full_graph_batch(emap, amap, samples, annos, size_by_sha, crossings_by_sid)
        results[name] = sc
        print(
            f"{name:38s} | {sc['TP']:4d} | {sc['REV']:3d} | {sc['precision']*100:5.1f}% | "
            f"{sc['recall']*100:5.1f}% | {sc['f1']*100:5.1f}% | "
            f"{sc['complete_crossings']:2d}/{sc['crossings_total']:3d} | {sc['crossing_edge_recall']*100:6.1f}%"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(batch=args.batch, total_flips=total_flips,
                                            docs_flipped=docs_flipped, results=results), indent=2) + "\n", encoding="utf-8")
        print("Saved to", args.out)


if __name__ == "__main__":
    main()
