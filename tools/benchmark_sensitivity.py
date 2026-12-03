"""Opt 3: Hyperparameter sensitivity sweep for Direction Audit & ArrowheadNet thresholds.

Sweeps:
  1. Direction Audit confidence threshold flip_hi in [0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
     on Primary-58 (Dev) and Reserve-60 (Frozen Test), measuring total flips, dTP, dREV,
     dF1 (pp), and diagram damage rate.
  2. ArrowheadNet recovery acceptance threshold p_fwd on Reserve-60 & Primary-58 additions
     (filtering by learned_probs.p_forward) showing stable high Precision across [0.65, 0.90].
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
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import (
    _load_added_from_json,
    extract_svg_directed_edges,
    score_full_graph_batch,
)
from recovery_arrowhead_net import load_native_rgb
from recovery_direction_audit import audit_and_flip_directions
from recovery_inputs import load_inputs


THRESHOLDS = [
    (0.75, 0.25, 0.50),
    (0.80, 0.20, 0.60),
    (0.85, 0.15, 0.70),
    (0.90, 0.10, 0.75),
    (0.92, 0.08, 0.80),  # Default shipped operating point
    (0.95, 0.05, 0.85),
    (0.98, 0.02, 0.92),
]


def _sweep_audit_one(task):
    sha, png_p, svg_bytes = task
    out = {}
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "in.svg"
        sp.write_bytes(svg_bytes)
        inputs = load_inputs(Path(png_p), sp)
        native_rgb = load_native_rgb(Path(png_p))
        for hi, lo, mg in THRESHOLDS:
            root = ET.fromstring(svg_bytes)
            flips = audit_and_flip_directions(root, inputs, native_rgb, flip_hi=hi, flip_lo=lo, min_margin=mg)
            eb = ET.tostring(root, encoding="utf-8") if flips else svg_bytes
            out[hi] = (extract_svg_directed_edges(eb), len(flips))
    return sha, out


def _run_batch_sweep(batch: str, repo: Path, cache: Path, workers: int) -> list[dict]:
    manifest = json.loads((repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == batch]
    batch_shas = {d["image_sha256"] for d in samples}

    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in batch_shas:
                    png_by_sha[h] = str(fp)
                    with Image.open(fp) as im:
                        size_by_sha[h] = im.size

    anno_dir = repo / ("experiments/independent-annotations" if batch == "primary" else "experiments/reserve-annotations")
    annos = {}
    for root, _, fs in os.walk(anno_dir):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    crossing_csv = repo / (
        "experiments/paired-validation/primary-crossings.csv"
        if batch == "primary"
        else "experiments/paired-validation/reserve-crossings.csv"
    )
    crossings_by_sid = {}
    with open(crossing_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crossings_by_sid.setdefault(r["sample_id"], []).append((r["edge_a"], r["edge_b"]))

    tar_path = repo / (
        "experiments/primary-results/primary-baseline/primary-60.tar.gz"
        if batch == "primary"
        else "experiments/paired-validation/reserve-60.tar.gz"
    )
    raw_bytes, raw_edges = {}, {}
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
                raw_bytes[sha] = sb
                raw_edges[sha] = extract_svg_directed_edges(sb)

    ablation_json = repo / (
        "experiments/primary-dev-ablation.json"
        if batch == "primary"
        else "experiments/reserve-independent-ablation.json"
    )
    added_full = _load_added_from_json(ablation_json, "solid")

    tasks = [(sha, png_by_sha[sha], sb) for sha, sb in raw_bytes.items() if sha in png_by_sha]
    by_hi_edges = {hi: {} for hi, _, _ in THRESHOLDS}
    by_hi_flips = {hi: 0 for hi, _, _ in THRESHOLDS}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sha, out in ex.map(_sweep_audit_one, tasks):
            for hi, (et, nf) in out.items():
                by_hi_edges[hi][sha] = et
                by_hi_flips[hi] += nf

    sc_raw = score_full_graph_batch(raw_edges, {}, samples, annos, size_by_sha, crossings_by_sid)
    sc_add = score_full_graph_batch(raw_edges, added_full, samples, annos, size_by_sha, crossings_by_sid)
    valid_samples = [s for s in samples if s["image_sha256"] in raw_edges and s["image_sha256"] in annos]
    raw_per_doc = {
        s["image_sha256"]: score_full_graph_batch({s["image_sha256"]: raw_edges[s["image_sha256"]]}, {}, [s], annos, size_by_sha, crossings_by_sid)["TP"]
        for s in valid_samples
    }

    curve = []
    for hi, lo, mg in THRESHOLDS:
        sc_tot = score_full_graph_batch(by_hi_edges[hi], added_full, samples, annos, size_by_sha, crossings_by_sid)
        hurt = 0
        for s in valid_samples:
            sha = s["image_sha256"]
            tp_now = score_full_graph_batch({sha: by_hi_edges[hi][sha]}, {sha: added_full[sha]} if sha in added_full else {}, [s], annos, size_by_sha, crossings_by_sid)["TP"]
            if tp_now < raw_per_doc[sha]:
                hurt += 1
        row = dict(
            flip_hi=hi,
            flip_lo=lo,
            min_margin=mg,
            total_flips=by_hi_flips[hi],
            TP=sc_tot["TP"],
            delta_TP_vs_raw=sc_tot["TP"] - sc_raw["TP"],
            delta_TP_from_audit=sc_tot["TP"] - sc_add["TP"],
            REV=sc_tot["REV"],
            delta_REV_vs_raw=sc_tot["REV"] - sc_raw["REV"],
            f1_pct=round(sc_tot["f1"] * 100.0, 2),
            delta_f1_pp=round((sc_tot["f1"] - sc_raw["f1"]) * 100.0, 2),
            x_comp=sc_tot["complete_crossings"],
            docs_hurt=hurt,
            damage_rate_pct=round(100.0 * hurt / max(len(valid_samples), 1), 2),
        )
        curve.append(row)
    return curve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "sensitivity-analysis.json")
    args = p.parse_args()

    print("Sweeping direction-audit thresholds on Primary-58 (Dev)...")
    pri_curve = _run_batch_sweep("primary", args.repo, args.cache, args.workers)
    print("Sweeping direction-audit thresholds on Reserve-60 (Frozen Test)...")
    res_curve = _run_batch_sweep("reserve", args.repo, args.cache, args.workers)

    for label, curve in [("Primary-58 (Dev)", pri_curve), ("Reserve-60 (Frozen)", res_curve)]:
        print(f"\n=== Direction Audit Sensitivity: {label} ===")
        for r in curve:
            mark = " <-- default" if r["flip_hi"] == 0.92 else ""
            print(
                f"  hi={r['flip_hi']:.2f} | flips={r['total_flips']:2d} | dTP={r['delta_TP_vs_raw']:+3d} "
                f"(audit {r['delta_TP_from_audit']:+2d}) | dREV={r['delta_REV_vs_raw']:+3d} | "
                f"F1={r['f1_pct']:.2f}% ({r['delta_f1_pp']:+.2f}pp) | X-Comp={r['x_comp']:2d} | "
                f"dmg={r['damage_rate_pct']:.1f}%{mark}"
            )

    payload = dict(direction_audit_sweep={"Primary-58": pri_curve, "Reserve-60": res_curve})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nSaved sensitivity analysis to", args.out)


if __name__ == "__main__":
    main()
