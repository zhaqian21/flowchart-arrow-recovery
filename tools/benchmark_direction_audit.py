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

from evaluate_full_graph import extract_svg_directed_edges, score_full_graph_batch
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


def load_audited_batch(batch, repo, cache, workers, *, flip_hi=0.92, flip_lo=0.08, min_margin=0.80):
    """Read the frozen predictions once and replay only the CPU direction check."""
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
    receipt = json.loads((anno_dir / f"{batch}-receipt.json").read_text(encoding="utf-8"))
    expected = {s["image_sha256"]: s["id"] for s in samples}
    for entry in receipt["samples"]:
        path = anno_dir / entry["annotation_path"]
        content = path.read_bytes().replace(b"\r\n", b"\n")
        sha = entry["image_sha256"]
        if sha in annos or expected.get(sha) != entry["id"]:
            raise ValueError(f"Unexpected or duplicate reference in {path}")
        if hashlib.sha256(content).hexdigest() != entry["annotation_sha256"]:
            raise ValueError(f"Frozen annotation hash mismatch for {path}")
        annos[sha] = json.loads(content)
        if annos[sha]["image_sha256"] != sha:
            raise ValueError(f"Reference image mismatch for {path}")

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
    raw_bytes_by_sha = {}
    raw_edges = {}
    seen = set()
    with tarfile.open(tar_path) as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha not in batch_shas:
                continue
            if sha in seen:
                raise ValueError(f"Duplicate generation for {sha}")
            seen.add(sha)
            if st.get("final_svg_valid"):
                sb = tf.extractfile(members[svg_name]).read()
                if hashlib.sha256(sb).hexdigest() != st["sha256"]["result.svg"]:
                    raise ValueError(f"SVG hash mismatch for {sha}")
                raw_bytes_by_sha[sha] = sb
                raw_edges[sha] = extract_svg_directed_edges(sb)

    if len(batch_shas) != len(samples) or seen != batch_shas:
        raise ValueError(f"Archive does not match the {batch} manifest")
    if batch_shas - png_by_sha.keys() or batch_shas - annos.keys():
        raise ValueError(f"Missing input PNGs or annotations for {batch}")

    t0 = time.perf_counter()
    tasks = [(sha, png_by_sha[sha], sb, flip_hi, flip_lo, min_margin)
             for sha, sb in raw_bytes_by_sha.items()]
    audited_edges = {}
    total_flips = 0
    docs_flipped = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sha, edges_tuple, flips in ex.map(_audit_one, tasks):
            audited_edges[sha] = edges_tuple
            if flips:
                total_flips += len(flips)
                docs_flipped += 1
    dt = time.perf_counter() - t0
    print(f"[{batch}] Audited {len(audited_edges)} SVGs in {dt:.1f}s: flipped {total_flips} arrows across {docs_flipped} docs.")

    ablation_json = repo / (
        "experiments/primary-dev-ablation.json"
        if batch == "primary"
        else "experiments/reserve-independent-ablation.json"
    )
    configs = ("baseline", "hybrid", "attach", "solid")
    additions = {key: {} for key in configs}
    for row in json.loads(ablation_json.read_text(encoding="utf-8"))["results"]:
        config = row["config"]
        if config not in additions:
            continue
        sha = row["sha"]
        if (row["status"] != "ok" or sha in additions[config]
                or expected.get(sha) != row["sample_id"] or row["added_count"] != len(row["added"])):
            raise ValueError(f"Invalid cached {config} result for {sha}")
        additions[config][sha] = row["added"]
    for config, rows in additions.items():
        if rows.keys() != raw_edges.keys():
            raise ValueError(f"Incomplete cached {config} results for {batch}")

    return dict(batch=batch, samples=samples, annos=annos, size_by_sha=size_by_sha,
                crossings_by_sid=crossings_by_sid, raw_edges=raw_edges, audited_edges=audited_edges,
                additions=additions, total_flips=total_flips, docs_flipped=docs_flipped)


def methods(pack):
    raw = pack["raw_edges"]
    audited = pack["audited_edges"]
    additions = pack["additions"]
    return {
        "raw": (raw, {}),
        "baseline": (raw, additions["baseline"]),
        "hybrid": (raw, additions["hybrid"]),
        "attach": (raw, additions["attach"]),
        "ours_full": (raw, additions["solid"]),
        "direction_audit": (audited, {}),
        "ours_full_audit": (audited, additions["solid"]),
    }


def audit_report(pack):
    labels = {
        "raw": "Unlimited-SVG (Raw)",
        "baseline": "Unlimited-SVG + baseline",
        "hybrid": "Unlimited-SVG + hybrid",
        "attach": "Unlimited-SVG + attach",
        "ours_full": "Unlimited-SVG + ours_full (add only)",
        "direction_audit": "Unlimited-SVG + direction_audit",
        "ours_full_audit": "Unlimited-SVG + ours_full + dir_audit",
    }
    results = {}
    for key, (edges, added) in methods(pack).items():
        results[labels[key]] = score_full_graph_batch(
            edges, added, pack["samples"], pack["annos"], pack["size_by_sha"], pack["crossings_by_sid"]
        )
    return dict(batch=pack["batch"], total_flips=pack["total_flips"],
                docs_flipped=pack["docs_flipped"], results=results)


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

    pack = load_audited_batch(args.batch, args.repo, args.cache, args.workers,
                              flip_hi=args.flip_hi, flip_lo=args.flip_lo, min_margin=args.min_margin)
    report = audit_report(pack)
    print(f"{'Method':38s} | {'TP':4s} | {'REV':3s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'X-Comp':6s} | {'X-EdgeR':7s}")
    print("-" * 92)
    for name, sc in report["results"].items():
        print(
            f"{name:38s} | {sc['TP']:4d} | {sc['REV']:3d} | {sc['precision']*100:5.1f}% | "
            f"{sc['recall']*100:5.1f}% | {sc['f1']*100:5.1f}% | "
            f"{sc['complete_crossings']:2d}/{sc['crossings_total']:3d} | {sc['crossing_edge_recall']*100:6.1f}%"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Saved to", args.out)


if __name__ == "__main__":
    main()
