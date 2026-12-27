"""Pixel-level spatial ground-truth evaluator for primary-60 ablation outputs.

Maps every recovered arrow's SVG polyline & tip back to native PNG pixels and
verifies against experiments/independent-annotations/ (arrow_tip_px, node bboxes)
and experiments/paired-validation/primary-crossings.csv.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import xml.etree.ElementTree as ET

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from recovery_arrowhead_net import fit_native_transform


def _parse_svg_path_points(d: str) -> np.ndarray:
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)]
    if len(nums) < 4:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(nums[: (len(nums) // 2) * 2], dtype=float).reshape(-1, 2)


def _svg_viewport(svg_bytes: bytes):
    root = ET.fromstring(svg_bytes)
    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
        return parts[0], parts[1], parts[2], parts[3]
    w = float(re.sub(r"[^0-9.]", "", root.attrib["width"]))
    h = float(re.sub(r"[^0-9.]", "", root.attrib["height"]))
    return 0.0, 0.0, w, h


def _point_to_bbox_dist(pt: np.ndarray, bbox) -> float:
    x0, y0, x1, y1 = bbox
    dx = max(x0 - pt[0], 0.0, pt[0] - x1)
    dy = max(y0 - pt[1], 0.0, pt[1] - y1)
    return float(np.hypot(dx, dy))


def native_node_box(node: dict | None):
    """Read an xyxy box in the original PNG frame, never a source layout box."""
    if node is None:
        return None
    for key in ("bbox_px", "bbox_xyxy_px", "native_bbox"):
        box = node.get(key)
        if box is None:
            continue
        if (len(box) != 4 or not all(np.isfinite(value) for value in box)
                or box[0] > box[2] or box[1] > box[3]):
            raise ValueError(f"Invalid {key} for node {node.get('id')}: {box}")
        return box
    return None


def reference_edge_id(edge: dict) -> str:
    """Keep explicit edge identity, including parallel arrows with the same endpoints."""
    identifier = edge.get("id") or edge.get("edge_id")
    if not identifier:
        raise ValueError("Missing reference edge id or edge_id")
    return identifier


def _edge_tip_and_boxes(edge: dict, nodes_by_id: dict):
    tip = edge.get("arrow_tip_px")
    tip_pt = np.asarray(tip, dtype=float) if tip and len(tip) == 2 else None
    src_node = nodes_by_id.get(edge.get("source"))
    tgt_node = nodes_by_id.get(edge.get("target"))
    src_box = native_node_box(src_node)
    tgt_box = native_node_box(tgt_node)
    if tip_pt is None and edge.get("visible_route_segments_px"):
        segs = edge["visible_route_segments_px"]
        if segs and segs[-1]:
            tip_pt = np.asarray(segs[-1][-1], dtype=float)
    if tip_pt is None and edge.get("shaft_cubic_px"):
        tip_pt = np.asarray(edge["shaft_cubic_px"][-1], dtype=float)
    src_pt = None
    if edge.get("visible_route_segments_px") and edge["visible_route_segments_px"][0]:
        src_pt = np.asarray(edge["visible_route_segments_px"][0][0], dtype=float)
    elif edge.get("shaft_cubic_px"):
        src_pt = np.asarray(edge["shaft_cubic_px"][0], dtype=float)
    return tip_pt, src_pt, src_box, tgt_box


def evaluate_ablation(ablation_path: Path, repo: Path, *, batch: str = "primary",
                      tip_tol_px: float = 32.0, src_tol_px: float = 45.0):
    data = json.loads(ablation_path.read_text(encoding="utf-8"))

    # Load native image sizes from annotations or frozen-inputs
    anno_dir = repo / ("experiments/independent-annotations" if batch == "primary" else "experiments/reserve-annotations")
    annos = {}
    for root, _, fs in os.walk(anno_dir):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    # Load native image sizes from frozen-inputs as fallback when size_px is None
    from PIL import Image
    import hashlib
    size_by_sha = {}
    cache_dir = Path(r"D:\ICME\independent-validation-data\frozen-inputs")
    if cache_dir.exists():
        for root, _, fs in os.walk(cache_dir):
            for fn in fs:
                if fn.lower().endswith(".png"):
                    fp = Path(root, fn)
                    h = hashlib.sha256(fp.read_bytes()).hexdigest()
                    with Image.open(fp) as im:
                        size_by_sha[h] = im.size  # (w, h)

    # Load SVG viewports from batch archive
    vp_by_sha = {}
    tar_path = repo / (
        "experiments/primary-results/primary-baseline/primary-60.tar.gz"
        if batch == "primary"
        else "experiments/paired-validation/reserve-60.tar.gz"
    )
    with tarfile.open(tar_path) as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha and svg_name in members and st.get("final_svg_valid"):
                vp_by_sha[sha] = _svg_viewport(tf.extractfile(members[svg_name]).read())

    # Load batch crossings
    crossing_csv = repo / (
        "experiments/paired-validation/primary-crossings.csv"
        if batch == "primary"
        else "experiments/paired-validation/reserve-crossings.csv"
    )
    crossing_edges = set()
    with open(crossing_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = r["sample_id"]
            crossing_edges.add((sid, r["edge_a"]))
            crossing_edges.add((sid, r["edge_b"]))

    summary = {}
    for cfg in ["baseline", "hybrid", "attach", "solid"]:
        rows = [r for r in data["results"] if r["config"] == cfg]
        counts = Counter()
        by_mode = Counter()
        by_style = Counter()
        crossing_hits = set()
        fp_examples = []

        for r in rows:
            sha = r["sha"]
            anno = annos.get(sha)
            vp = vp_by_sha.get(sha)
            nsz = size_by_sha.get(sha) or (tuple(anno["size_px"]) if anno and anno.get("size_px") else None)
            if not anno or not vp or not nsz:
                continue
            x0, y0, vw, vh = vp
            scale = 2.0
            aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
            factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))
            nodes_by_id = {n["id"]: n for n in anno.get("nodes", [])}

            for a in r["added"]:
                svg_pts = _parse_svg_path_points(a["d"])
                if len(svg_pts) < 2:
                    continue
                # SVG -> analysis -> native
                ana_pts = np.column_stack([(svg_pts[:, 0] - x0) * scale, (svg_pts[:, 1] - y0) * scale])
                nat_pts = (ana_pts - offset) / factor
                p_src, p_tgt = nat_pts[0], nat_pts[-1]

                best_match = None
                best_rev = None
                for e in anno.get("edges", []):
                    tip_pt, src_pt, src_box, tgt_box = _edge_tip_and_boxes(e, nodes_by_id)
                    if tip_pt is None:
                        continue
                    d_tip_fwd = float(np.linalg.norm(p_tgt - tip_pt))
                    d_tip_rev = float(np.linalg.norm(p_src - tip_pt))

                    # Check source proximity (either to src_box or src_pt)
                    d_src_fwd = 1e9
                    if src_box:
                        d_src_fwd = min(d_src_fwd, _point_to_bbox_dist(p_src, src_box))
                    if src_pt is not None:
                        d_src_fwd = min(d_src_fwd, float(np.linalg.norm(p_src - src_pt)))

                    if d_tip_fwd <= tip_tol_px and d_src_fwd <= src_tol_px:
                        score = d_tip_fwd + 0.5 * d_src_fwd
                        if best_match is None or score < best_match[0]:
                            best_match = (score, e)
                    elif d_tip_rev <= tip_tol_px:
                        d_src_rev = 1e9
                        if src_box:
                            d_src_rev = min(d_src_rev, _point_to_bbox_dist(p_tgt, src_box))
                        if src_pt is not None:
                            d_src_rev = min(d_src_rev, float(np.linalg.norm(p_tgt - src_pt)))
                        if d_src_rev <= src_tol_px:
                            best_rev = e

                ev = a.get("evidence", {})
                sm = ev.get("source_attach_mode", "template")
                tm = ev.get("target_attach_mode", "template")
                n_native = int(sm == "native_node") + int(tm == "native_node")
                mode_key = f"native={n_native}"
                style_key = "solid" if a.get("is_solid") else "dashed"

                if best_match is not None:
                    verdict = "TP"
                    eid = reference_edge_id(best_match[1])
                    if (r["sample_id"], eid) in crossing_edges:
                        crossing_hits.add((r["sample_id"], eid))
                elif best_rev is not None:
                    verdict = "REV"
                else:
                    verdict = "FP_or_shift"
                    if len(fp_examples) < 10:
                        fp_examples.append((os.path.basename(r["sample_id"]), style_key, mode_key, a.get("source"), a.get("target"), round(a.get("arrow_score", 0), 3)))

                counts[verdict] += 1
                by_mode[(mode_key, verdict)] += 1
                by_style[(style_key, verdict)] += 1

        tot = sum(counts.values())
        tp = counts["TP"]
        prec = tp / max(tot, 1)
        summary[cfg] = dict(total=tot, TP=tp, REV=counts["REV"], FP=counts["FP_or_shift"],
                            precision=round(prec, 4), crossing_edges_recovered=len(crossing_hits))
        print(f"=== {cfg.upper()} | total={tot} TP={tp} REV={counts['REV']} FP={counts['FP_or_shift']} | Spatial Precision={prec*100:.1f}% | Crossing GT edges={len(crossing_hits)} ===")
        print("  By native-node count:", {k: v for k, v in sorted(by_mode.items())})
        print("  By line style:       ", {k: v for k, v in sorted(by_style.items())})
        if cfg == "solid" and fp_examples:
            print("  Sample FP/shift in solid:", fp_examples[:6])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", choices=["primary", "reserve"], default="primary")
    p.add_argument("--ablation", type=Path, default=None)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    args = p.parse_args()
    ablation = args.ablation or (args.repo / "experiments" / (
        "primary-dev-ablation.json" if args.batch == "primary" else "reserve-independent-ablation.json"
    ))
    evaluate_ablation(ablation, args.repo, batch=args.batch)


if __name__ == "__main__":
    main()
