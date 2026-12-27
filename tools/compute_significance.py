"""Paired document-level tests and micro scores for cached Unlimited-SVG predictions.

Keep valid-output and all-assigned cohorts separate. The same audited predictions,
reference annotations and cached additions drive all stages of the ablation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from benchmark_direction_audit import audit_report, load_audited_batch, methods
from evaluate_full_graph import score_full_graph_batch


def _score_documents(pack):
    per_doc = {}
    for method, (edges, additions) in methods(pack).items():
        rows = []
        for sample in pack["samples"]:
            sha = sample["image_sha256"]
            prediction = {sha: edges[sha]} if sha in edges else {}
            score = score_full_graph_batch(
                prediction, additions, [sample], pack["annos"], pack["size_by_sha"], pack["crossings_by_sid"]
            )
            rows.append(dict(batch=pack["batch"], sample_id=sample["id"], sha=sha, method=method, **score))
        per_doc[method] = rows
    return per_doc


def _valid_only(scores):
    return {key: [row for row in rows if row["valid_svgs"]] for key, rows in scores.items()}


def _micro_scores(rows):
    totals = {key: sum(row[key] for row in rows) for key in (
        "valid_svgs", "gt_edges", "pred_edges", "TP", "REV", "crossings_total",
        "complete_crossings", "partial_crossings",
    )}
    tp, pred, gt = totals["TP"], totals["pred_edges"], totals["gt_edges"]
    return dict(n_diagrams=len(rows), **totals, precision=round(tp / max(1, pred), 6),
                recall=round(tp / max(1, gt), 6), f1=round(2 * tp / max(1, gt + pred), 6))


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _paired_bootstrap_and_tests(docs_a: list[dict], docs_b: list[dict], *, n_boot: int = 10000, seed: int = 20261204) -> dict:
    """Compare treatment docs_b vs control docs_a across paired diagrams."""
    n = len(docs_a)
    if n == 0 or n != len(docs_b):
        raise ValueError("Expected equal, non-empty paired document lists")
    for a, b in zip(docs_a, docs_b):
        if a["sha"] != b["sha"] or a["gt_edges"] != b["gt_edges"]:
            raise ValueError("Paired scores must use the same document and reference edges")

    tp_a = np.array([d["TP"] for d in docs_a], dtype=np.float64)
    tp_b = np.array([d["TP"] for d in docs_b], dtype=np.float64)
    pred_a = np.array([d["pred_edges"] for d in docs_a], dtype=np.float64)
    pred_b = np.array([d["pred_edges"] for d in docs_b], dtype=np.float64)
    gt = np.array([d["gt_edges"] for d in docs_a], dtype=np.float64)
    rev_a = np.array([d["REV"] for d in docs_a], dtype=np.float64)
    rev_b = np.array([d["REV"] for d in docs_b], dtype=np.float64)
    xc_a = np.array([d["complete_crossings"] for d in docs_a], dtype=np.float64)
    xc_b = np.array([d["complete_crossings"] for d in docs_b], dtype=np.float64)
    d_tp = tp_b - tp_a
    d_crossings = xc_b - xc_a
    # The per-document CSV displays rounded F1. Rank differences from counts
    # instead, rounding only floating-point noise for tied signed ranks.
    f1_a = 2 * tp_a / np.maximum(pred_a + gt, 1)
    f1_b = 2 * tp_b / np.maximum(pred_b + gt, 1)
    d_f1 = np.round(f1_b - f1_a, decimals=12)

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
    boot_crossings = d_crossings[idx].sum(axis=1)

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
    nz_f1 = d_f1[d_f1 != 0]
    w_f1_p = float(stats.wilcoxon(nz_f1, alternative="greater").pvalue) if len(nz_f1) > 0 else 1.0

    n_imp = int(np.sum(d_tp > 0))
    n_hurt = int(np.sum(d_tp < 0))
    n_tie = int(np.sum(d_tp == 0))
    sign_p = float(stats.binomtest(n_imp, n_imp + n_hurt, 0.5, alternative="greater").pvalue) if (n_imp + n_hurt) > 0 else 1.0
    x_imp = int(np.sum(d_crossings > 0))
    x_hurt = int(np.sum(d_crossings < 0))
    x_sign_p = (stats.binomtest(x_imp, x_imp + x_hurt, 0.5, alternative="greater").pvalue
                if x_imp + x_hurt else 1.0)

    return dict(
        n_diagrams=n,
        delta_TP_total=int(obs_total_dtp),
        delta_REV_total=int(np.sum(rev_b - rev_a)),
        delta_complete_crossings=int(np.sum(d_crossings)),
        boot95_delta_complete_crossings=np.percentile(boot_crossings, [2.5, 97.5]).round(1).tolist(),
        complete_crossings_win_tie_loss=[x_imp, n - x_imp - x_hurt, x_hurt],
        sign_test_complete_crossings_p=float(f"{x_sign_p:.3e}"),
        delta_TP_mean_per_doc=round(obs_mean_dtp, 4),
        boot95_delta_TP_total=[round(float(np.percentile(boot_total_dtp, 2.5)), 1), round(float(np.percentile(boot_total_dtp, 97.5)), 1)],
        boot95_delta_TP_mean=[round(float(np.percentile(boot_mean_dtp, 2.5)), 4), round(float(np.percentile(boot_mean_dtp, 97.5)), 4)],
        micro_delta_F1_pp=round(obs_micro_df1, 3),
        boot95_micro_delta_F1_pp=[round(float(np.percentile(boot_micro_df1, 2.5)), 3), round(float(np.percentile(boot_micro_df1, 97.5)), 3)],
        wilcoxon_TP_p=float(f"{w_tp_p:.3e}"),
        wilcoxon_F1_p=float(f"{w_f1_p:.3e}"),
        F1_win_tie_loss=[int(np.sum(d_f1 > 0)), int(np.sum(d_f1 == 0)), int(np.sum(d_f1 < 0))],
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
    p.add_argument("--tables-dir", type=Path, help="Also write audit, ablation and topology tables from the same runs")
    args = p.parse_args()

    pri = load_audited_batch("primary", args.repo, args.cache, args.workers)
    res = load_audited_batch("reserve", args.repo, args.cache, args.workers)
    primary = _score_documents(pri)
    reserve = _score_documents(res)
    combined = {key: primary[key] + reserve[key] for key in primary}
    cohorts = {
        "Primary-58": _valid_only(primary),
        "Reserve-60": reserve,
        "Combined-118": _valid_only(combined),
        "Primary-60": primary,
        "Combined-120": combined,
    }

    if args.tables_dir:
        from evaluate_topology_and_breakdown import topology_report

        args.tables_dir.mkdir(parents=True, exist_ok=True)
        for pack in (pri, res):
            path = args.tables_dir / f"{pack['batch']}-full-graph-audit.json"
            path.write_text(json.dumps(audit_report(pack), indent=2) + "\n", encoding="utf-8")
        topology = topology_report(pri, res)
        (args.tables_dir / "topology-and-breakdown.json").write_text(
            json.dumps(topology, indent=2) + "\n", encoding="utf-8"
        )
        _write_csv(args.tables_dir / "full-graph-documents.csv", [
            row for rows in combined.values() for row in rows
        ])
        _write_csv(args.tables_dir / "full-graph-ablation.csv", [
            dict(split=split, method=key, **_micro_scores(rows))
            for split, scores in cohorts.items() for key, rows in scores.items()
        ])

    comparisons = [
        ("ours_full_vs_raw", "raw", "ours_full"),
        ("ours_full_audit_vs_raw", "raw", "ours_full_audit"),
        ("ours_full_vs_baseline", "baseline", "ours_full"),
        ("ours_full_audit_vs_baseline", "baseline", "ours_full_audit"),
        ("ours_full_audit_vs_ours_full", "ours_full", "ours_full_audit"),
    ]

    report = {"n_bootstrap": args.n_boot, "seed": 20261204, "alternative": "greater", "splits": {}}
    for split_name, split_data in cohorts.items():
        if len(split_data["raw"]) != int(split_name.rsplit("-", 1)[1]):
            raise ValueError(f"Unexpected cohort size for {split_name}")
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
