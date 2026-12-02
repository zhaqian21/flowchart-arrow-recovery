"""Select independent development layouts and diagnose paired deletion/intact runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import resvg_py
from scipy.spatial import cKDTree

from benchmark_recovery import select_cases, square_layout
from crossing_geometry import flatten_svg_path, proper_crossings
from recover_arrows import recover


SEED = "flowgen-dash-development-v2/"
METHODS = ("v1", "v2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def select(screening, count, holdout, real_manifest):
    held = read(holdout)
    real = read(real_manifest)
    families = {row["family"] for row in [*held, *real["samples"]]}

    def order(key):
        return hashlib.sha256((SEED + key).encode()).hexdigest()

    samples = select_cases(screening, count, excluded_families=families, order_key=order)
    return dict(purpose="Development only. One crossing dashed target per topology.",
                dataset_revision=real["dataset_revision"], seed=SEED,
                holdout_sha256=hashlib.sha256(holdout.read_bytes()).hexdigest(),
                real_manifest_sha256=hashlib.sha256(real_manifest.read_bytes()).hexdigest(),
                samples=samples)


def sample_shaft(path):
    """Approximately one reference point per SVG unit, indexed by arclength."""
    pts = np.asarray(path)
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(2, math.ceil(cumulative[-1]) + 1)
    stops = np.linspace(0, cumulative[-1], n)
    return np.column_stack([np.interp(stops, cumulative, pts[:, axis]) for axis in (0, 1)])


def target_evidence(report, path):
    """Attribute dash centers after inference. This proximity audit is approximate at crossings."""
    geometry = report["trace_geometry"]
    frame = report["trace_frame"]
    # The input raster may have been translated into the predicted SVG frame.
    # Translate its reference centerline by the same amount before comparison.
    reference = sample_shaft(path) + np.asarray(frame["shift"]) / frame["scale"]
    centers = np.asarray(geometry["dashes_xy"]).reshape(-1, 2) / frame["scale"] + frame["origin"]
    distance, index = cKDTree(reference).query(centers)
    near = distance <= 3

    def match(chain):
        close = near[chain]
        count = int(close.sum())
        # Ignore an unrelated shaft merely crossing the target at one point.
        if count < 3 or count / len(chain) < 0.8:
            return None
        along = index[np.asarray(chain)[close]]
        return dict(dashes=count, span_fraction=round(float(np.ptp(along)) / (len(reference) - 1), 3))

    raw = [hit for chain in geometry["chains_before"] if (hit := match(chain)) is not None]
    decisions = dict(zip(geometry["proposed_order"], geometry["route_decisions"], strict=True))
    final = []
    for i, (chain, status) in enumerate(zip(geometry["chains_after"], geometry["chain_results"], strict=True)):
        hit = match(chain)
        if hit is not None:
            final.append(dict(**hit, disposition=decisions.get(i, status)))
    return dict(dashes_near_target=int(near.sum()), raw_chains=raw, final_chains=final)


def evaluate_case(case, screening):
    original, deleted, paths = square_layout((screening / case["layout"]).read_bytes(), case)
    reference = proper_crossings(paths["removed"], paths["peer"], min_angle=0, endpoint_margin=0)
    if not reference:
        raise ValueError("No reference crossing in " + case["source"])
    result = dict(source=case["source"], target=case["target"])
    with tempfile.TemporaryDirectory() as temp:
        png, svg = Path(temp) / "input.png", Path(temp) / "prediction.svg"
        png.write_bytes(resvg_py.svg_to_bytes(svg_string=original, zoom=2, background="#ffffff"))
        for mode, markup in (("deleted", deleted), ("intact", original)):
            svg.write_text(markup, encoding="utf-8")
            for method in METHODS:
                _, report = recover(png, svg, method=method, trace_geometry=(mode == "deleted"))
                additions = [[a["source"], a["target"]] for a in report["added"]]
                record = dict(added=additions, false_additions=len(additions))
                if mode == "deleted":
                    matched = [a for a in report["added"] if [a["source"], a["target"]] == case["target"]]
                    crosses = [p for a in matched for p in proper_crossings(
                        flatten_svg_path(a["d"]), paths["peer"], min_angle=0, endpoint_margin=0)]
                    close = any(math.hypot(p.x - g.x, p.y - g.y) <= 12 for p in crosses for g in reference)
                    record.update(target_recovered=bool(matched), target_crossing_recovered=close,
                                  false_additions=len(additions) - int(bool(matched)),
                                  stages=report["stages"], target_evidence=target_evidence(report, paths["removed"]))
                result.setdefault(method, {})[mode] = record
    return result


def summarize(rows):
    summary = {}
    for method in METHODS:
        deleted = [r[method]["deleted"] for r in rows]
        summary[method] = dict(cases=len(rows), target_edges=sum(r["target_recovered"] for r in deleted),
                               target_crossings=sum(r["target_crossing_recovered"] for r in deleted),
                               false_on_deletion=sum(r["false_additions"] for r in deleted),
                               false_on_intact=sum(r[method]["intact"]["false_additions"] for r in rows))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("screening", type=Path)
    choose.add_argument("holdout", type=Path, help="Frozen deletion-control manifest")
    choose.add_argument("real_manifest", type=Path, help="Sealed real-prediction audit manifest")
    choose.add_argument("out", type=Path)
    choose.add_argument("--count", type=int, default=8)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("screening", type=Path)
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "select":
        if args.count < 1:
            p.error("--count must be positive")
        write(args.out, select(args.screening, args.count, args.holdout, args.real_manifest))
    else:
        rows = [evaluate_case(case, args.screening) for case in read(args.manifest)["samples"]]
        write(args.out, dict(diagnostic="Dash centers within 3 SVG units of the reference. "
                        "Target-like chains require at least three such centers and at least 80% purity. "
                        "Span is the arclength range covered, not a continuous coverage score.",
                        summary=summarize(rows), samples=rows))


if __name__ == "__main__":
    main()
