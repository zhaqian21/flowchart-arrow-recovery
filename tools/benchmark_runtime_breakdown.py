"""Opt 4: Single-thread CPU per-module runtime breakdown on stratified Reserve-60 diagrams.

Profiles exact wall-clock time of all 5 pipeline stages on 20 stratified Reserve-60
diagrams (5 per renderer: Graphviz, Mermaid, PlantUML, FlowVQA):
  1. Input loading & SVG rasterization (load_inputs)
  2. Dashed shaft tracing (propose_routes)
  3. Solid residual skeletonization & crossing pairing (propose_solid_routes)
  4. Orientation (Template + ArrowheadNet pure-NumPy) & 3-Tier attachment
  5. Corrective direction audit (audit_and_flip_directions)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recovery_arrowhead_net import load_arrowhead_net, load_native_rgb
from recovery_direction_audit import audit_and_flip_directions
from recovery_endpoints import orient_route
from recovery_inputs import load_inputs
from recovery_solid import propose_solid_routes
from recovery_trace import propose_routes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--per-group", type=int, default=5)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "runtime-breakdown.json")
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == "reserve"]
    selected = []
    by_g = {}
    for s in samples:
        g = s.get("group", "other")
        if by_g.get(g, 0) < args.per_group:
            selected.append(s)
            by_g[g] = by_g.get(g, 0) + 1
    sel_shas = {s["image_sha256"] for s in selected}

    png_by_sha = {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in sel_shas:
                    png_by_sha[h] = fp

    svg_by_sha = {}
    with tarfile.open(args.repo / "experiments/paired-validation/reserve-60.tar.gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha in sel_shas and svg_name in members and st.get("final_svg_valid"):
                svg_by_sha[sha] = tf.extractfile(members[svg_name]).read()

    # Warmup ArrowheadNet weights
    load_arrowhead_net()

    stages = ["load_and_raster", "dashed_trace", "solid_skeleton_crossing", "orient_and_attach", "direction_audit", "total"]
    timings = {k: [] for k in stages}

    for s in selected:
        sha = s["image_sha256"]
        if sha not in png_by_sha or sha not in svg_by_sha:
            continue
        png_p = png_by_sha[sha]
        svg_b = svg_by_sha[sha]
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "in.svg"
            sp.write_bytes(svg_b)

            t0 = time.perf_counter()
            inputs = load_inputs(png_p, sp)
            native_rgb = load_native_rgb(png_p)
            t1 = time.perf_counter()

            dashed_routes = propose_routes(
                inputs.ink,
                inputs.predicted_ink,
                inputs.node_mask,
                rgb=inputs.original_rgb,
            )
            t2 = time.perf_counter()

            solid_routes = propose_solid_routes(
                inputs.ink,
                inputs.predicted_ink,
                inputs.node_mask,
                rgb=inputs.original_rgb,
                scale=inputs.scale,
            )
            t3 = time.perf_counter()

            for r in list(dashed_routes) + list(solid_routes):
                orient_route(r, inputs, orientation="hybrid", native_rgb=native_rgb, extended_attachment=True)
            t4 = time.perf_counter()

            root = ET.fromstring(svg_b)
            audit_and_flip_directions(root, inputs, native_rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
            t5 = time.perf_counter()

            timings["load_and_raster"].append((t1 - t0) * 1000.0)
            timings["dashed_trace"].append((t2 - t1) * 1000.0)
            timings["solid_skeleton_crossing"].append((t3 - t2) * 1000.0)
            timings["orient_and_attach"].append((t4 - t3) * 1000.0)
            timings["direction_audit"].append((t5 - t4) * 1000.0)
            timings["total"].append((t5 - t0) * 1000.0)

    n = len(timings["total"])
    mean_tot = float(np.mean(timings["total"]))
    summary = {"n_diagrams": n, "device": "CPU (single-thread, zero GPU)", "stages": {}}
    print(f"\n=== Single-Thread CPU Runtime Breakdown (n={n} stratified Reserve-60 diagrams) ===")
    for st in stages:
        arr = np.array(timings[st], dtype=float)
        share = 100.0 * float(np.mean(arr)) / max(mean_tot, 1e-9)
        summary["stages"][st] = dict(
            median_ms=round(float(np.median(arr)), 1),
            mean_ms=round(float(np.mean(arr)), 1),
            p95_ms=round(float(np.percentile(arr, 95)), 1),
            share_pct=round(share, 1),
        )
        print(
            f"  {st:26s} | median={np.median(arr):7.1f} ms | mean={np.mean(arr):7.1f} ms | "
            f"p95={np.percentile(arr, 95):7.1f} ms | share={share:5.1f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved runtime breakdown to", args.out)


if __name__ == "__main__":
    main()
