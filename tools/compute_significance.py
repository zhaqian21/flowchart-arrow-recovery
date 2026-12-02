"""Paired statistical significance tests (Bootstrap 95% CI, Wilcoxon signed-rank, Sign test).

Computes per-diagram paired deltas across Primary-58, Reserve-60, and Combined-118
valid diagrams using the unified 1-to-1 Hungarian full-graph evaluator:
  1. Unlimited-SVG + ours_full (add only) vs Unlimited-SVG (Raw)
  2. Unlimited-SVG + ours_full + dir_audit vs Unlimited-SVG (Raw)
  3. Unlimited-SVG + ours_full (add only) vs Unlimited-SVG + baseline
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
from scipy import stats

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


def _audit_one(task):
    sha, png_p, svg_bytes = task
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "in.svg"
        sp.write_bytes(svg_bytes)
        root = ET.fromstring(svg_bytes)
        inputs = load_inputs(Path(png_p), sp)
        native_rgb = load_native_rgb(Path(png_p))
        flips = audit_and_flip_directions(root, inputs, native_rgb, flip_hi=0.92, flip_lo=0.08, min_margin=0.80)
        out_bytes = ET.tostring(root, encoding="utf-8") if flips else svg_bytes
        return sha, extract_svg_directed_edges(out_bytes)


def _load_batch_data(batch: str, repo: Path, cache: Path, workers: int = 6):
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
    raw_bytes_by_sha, raw_edges = {}, {}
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

    tasks = [(sha, png_by_sha[sha], sb) for sha, sb in raw_bytes_by_sha.items() if sha in png_by_sha]
    audited_edges = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sha, edges_tuple in ex.map(_audit_one, tasks):
            audited_edges[sha] = edges_tuple

    ablation_json = repo / (
        "experiments/primary-dev-ablation.json"
        if batch == "primary"
        else "experiments/reserve-independent-ablation.json"
    )
    added_base = _load_added_from_json(ablation_json, "baseline")
    added_full = _load_added_from_json(ablation_json, "solid")

    # Compute per-diagram scores for all 4 methods
    valid_samples = [s for s in samples if s["image_sha256"] in raw_edges and s["image_sha256"] in annos]
    methods = {
        "raw": (raw_edges, {}),
        "baseline": (raw_edges, added_base),
        "ours_full": (raw_edges, added_full),
        "ours_full_audit": (audited_edges, added_full),
    }
    per_doc = {k: [] for k in methods}
    for s in valid_samples:
        sha = s["image_sha256"]
        for mname, (rmap, amap) in methods.items():
            sub_raw = {sha: rmap[sha]}
            sub_add = {sha: amap[sha]} if sha in amap else {}
            sc = score_full_graph_batch(sub_raw, sub_add, [s], annos, size_by_sha, crossings_by_sid)
            sc["sample_id"] = s.get("sample_id") or s.get("id") or sha
            sc["sha"] = sha
            per_doc[mname].append(sc)
    return per_doc


def _paired_bootstrap_and_tests(docs_a: list[dict], docs_b: list[dict], *, n_boot: int = 10000, seed: int = 20261204) -> dict:
    """Compare treatment docs_b vs control docs_a across paired diagrams."""
    n = len(docs_a)
    assert n == len(docs_b) and n > 0

    tp_a = np.array([d["TP"] for d in docs_a], dtype=np.float64)
    tp_b = np.array([d["TP"] for d in docs_b], dtype=np.float64)
    pred_a = np.array([d["pred_edges"] for d in docs_a], dtype=np.float64)
    pred_b = np.array([d["pred_edges"] for d in docs_b], dtype=np.float64)
    gt = np.array([d["gt_edges"] for d in docs_a], dtype=np.float64)
    rev_a = np.array([d["REV"] for d in docs_a], dtype=np.float64)
    rev_b = np.array([d["REV"] for d in docs_b], dtype=np.float64)
    xc_a = np.array([d["complete_crossings"] for d in docs_a], dtype=np.float64)
    xc_b = np.array([d["complete_crossings"] for d in docs_b], dtype=np.float64)
    f1_a = np.array([d["f1"] for d in docs_a], dtype=np.float64)
    f1_b = np.array([d["f1"] for d in docs_b], dtype=np.float64)

    d_tp = tp_b - tp_a
    d_f1 = f1_b - f1_a

    def _micro_f1(tp_v, pred_v, gt_v):
        p = np.sum(tp_v) / max(np.sum(pred_v), 1.0)
        r = np.sum(tp_v) / max(np.sum(gt_v), 1.0)
        return 2.0 * p * r / max(p + r, 1e-12)

    obs_micro_df1 = (_micro_f1(tp_b, pred_b, gt) - _micro_f1(tp_a, pred_a, gt)) * 100.0
    obs_total_dtp = float(np.sum(d_tp))
    obs_mean_dtp = float(np.mean(d_tp))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_total_dtp = np.sum(d_tp[idx], axis=1)
    boot_mean_dtp = boot_total_dtp / n

    b_tp_a = np.sum(tp_a[idx], axis=1)
    b_tp_b = np.sum(tp_b[idx], axis=1)
    b_pr_a = np.maximum(np.sum(pred_a[idx], axis=1), 1.0)
    b_pr_b = np.maximum(np.sum(pred_b[idx], axis=1), 1.0)
    b_gt = np.maximum(np.sum(gt[idx], axis=1), 1.0)
    p_a_b = b_tp_a / b_pr_a
    r_a_b = b_tp_a / b_gt
    f1_a_b = 2.0 * p_a_b * r_a_b / np.maximum(p_a_b + r_a_b, 1e-12)
    p_b_b = b_tp_b / b_pr_b
    r_b_b = b_tp_b / b_gt
    f1_b_b = 2.0 * p_b_b * r_b_b / np.maximum(p_b_b + r_b_b, 1e-12)
    boot_micro_df1 = (f1_b_b - f1_a_b) * 100.0

    # Wilcoxon signed-rank test (one-sided, treatment > control)
    nz_tp = d_tp[d_tp != 0]
    w_tp_p = float(stats.wilcoxon(nz_tp, alternative="greater").pvalue) if len(nz_tp) > 0 else 1.0
    nz_f1 = d_f1[np.abs(d_f1) > 1e-9]
    w_f1_p = float(stats.wilcoxon(nz_f1, alternative="greater").pvalue) if len(nz_f1) > 0 else 1.0

    n_imp = int(np.sum(d_tp > 0))
    n_hurt = int(np.sum(d_tp < 0))
    n_tie = int(np.sum(d_tp == 0))
    sign_p = float(stats.binomtest(n_imp, n_imp + n_hurt, 0.5, alternative="greater").pvalue) if (n_imp + n_hurt) > 0 else 1.0

    return dict(
        n_diagrams=n,
        delta_TP_total=int(obs_total_dtp),
        delta_REV_total=int(np.sum(rev_b - rev_a)),
        delta_complete_crossings=int(np.sum(xc_b - xc_a)),
        delta_TP_mean_per_doc=round(obs_mean_dtp, 4),
        boot95_delta_TP_total=[round(float(np.percentile(boot_total_dtp, 2.5)), 1), round(float(np.percentile(boot_total_dtp, 97.5)), 1)],
        boot95_delta_TP_mean=[round(float(np.percentile(boot_mean_dtp, 2.5)), 4), round(float(np.percentile(boot_mean_dtp, 97.5)), 4)],
        micro_delta_F1_pp=round(obs_micro_df1, 3),
        boot95_micro_delta_F1_pp=[round(float(np.percentile(boot_micro_df1, 2.5)), 3), round(float(np.percentile(boot_micro_df1, 97.5)), 3)],
        wilcoxon_TP_p=float(f"{w_tp_p:.3e}"),
        wilcoxon_F1_p=float(f"{w_f1_p:.3e}"),
        sign_test_TP_p=float(f"{sign_p:.3e}"),
        docs_improved=n_imp,
        docs_tied=n_tie,
        docs_hurt=n_hurt,
        damage_rate_pct=round(100.0 * n_hurt / n, 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "statistical-significance.json")
    args = p.parse_args()

    print("Scoring Primary-58...")
    pri = _load_batch_data("primary", args.repo, args.cache, workers=args.workers)
    print("Scoring Reserve-60...")
    res = _load_batch_data("reserve", args.repo, args.cache, workers=args.workers)

    comb = {k: pri[k] + res[k] for k in pri}

    comparisons = [
        ("ours_full_vs_raw", "raw", "ours_full"),
        ("ours_full_audit_vs_raw", "raw", "ours_full_audit"),
        ("ours_full_vs_baseline", "baseline", "ours_full"),
    ]

    report = {"n_bootstrap": args.n_boot, "splits": {}}
    for split_name, split_data in [("Primary-58", pri), ("Reserve-60", res), ("Combined-118", comb)]:
        report["splits"][split_name] = {}
        print(f"\n=== {split_name} ===")
        for cname, ctrl, trt in comparisons:
            st = _paired_bootstrap_and_tests(split_data[ctrl], split_data[trt], n_boot=args.n_boot)
            report["splits"][split_name][cname] = st
            print(
                f"  {cname:24s} | dTP={st['delta_TP_total']:+3d} (95%CI {st['boot95_delta_TP_total']}) | "
                f"dF1={st['micro_delta_F1_pp']:+.2f}pp (95%CI {st['boot95_micro_delta_F1_pp']}) | "
                f"Wilcoxon p={st['wilcoxon_TP_p']:.2e} | Sign p={st['sign_test_TP_p']:.2e} | "
                f"W/T/L={st['docs_improved']}/{st['docs_tied']}/{st['docs_hurt']} (dmg={st['damage_rate_pct']}%)"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nSaved statistical significance report to", args.out)


if __name__ == "__main__":
    main()
