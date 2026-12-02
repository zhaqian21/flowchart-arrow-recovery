"""Compare resized and native dash extraction with identical tracing and direction rules."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import resvg_py
from scipy.spatial import cKDTree

from benchmark_recovery import select_cases, square_layout
from crossing_geometry import flatten_svg_path, proper_crossings
from diagnose_recovery import read, write, sample_shaft, target_evidence
from recover_arrows import recover


MODES = ("resized", "native")
SEED = "flowgen-native-resolution-v1/"


def select(screening, excluded, count):
    families = set()
    hashes = {}
    for path in excluded:
        data = read(path)
        families.update(c["family"] for c in (data if isinstance(data, list) else data["samples"]))
        hashes[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    samples = select_cases(screening, count, excluded_families=families,
                           order_key=lambda s: hashlib.sha256((SEED + s).encode()).hexdigest())
    return dict(seed=SEED, excluded_manifest_sha256=hashes, samples=samples)


def native_png(layout):
    root = ET.fromstring(layout)
    _, _, w, h = map(float, root.attrib["viewBox"].split())
    root.set("width", str(round(w * 2)))
    root.set("height", str(round(h * 2)))
    return resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"), background="#ffffff")


def reaches_both_nodes(report, path, target):
    reference = sample_shaft(path)
    frame = report["trace_frame"]
    reference += np.asarray(frame["shift"]) / frame["scale"]
    tree = cKDTree(reference)
    for route, ends in zip(report["trace_geometry"]["routes"], report["trace_geometry"]["route_end_nodes"], strict=True):
        if ends != target and ends[::-1] != target:
            continue
        points = np.asarray(route["points"]) / frame["scale"] + frame["origin"]
        distances, _ = tree.query(sample_shaft(points))
        if np.mean(distances <= 3) >= .8:
            return True
    return False


def evaluate_case(case, screening):
    raw = (screening / case["layout"]).read_bytes()
    original, deleted, paths = square_layout(raw, case)
    gold_crossings = proper_crossings(paths["removed"], paths["peer"], min_angle=0, endpoint_margin=0)
    if not gold_crossings:
        raise ValueError("Reference crossing is absent in " + case["source"])
    png_bytes = native_png(raw)
    result = dict(source=case["source"], target=case["target"], layout_sha256=case["layout_sha256"],
                  input_sha256=hashlib.sha256(png_bytes).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        png, svg = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
        png.write_bytes(png_bytes)
        for condition, markup in (("deleted", deleted), ("intact", original)):
            svg.write_text(markup, encoding="utf-8")
            for mode in MODES:
                start = time.monotonic()
                _, report = recover(png, svg, method="v2", extraction=mode, trace_geometry=condition == "deleted")
                added = report["added"]
                matches = [a for a in added if [a["source"], a["target"]] == case["target"]]
                crosses = [p for a in matches for p in proper_crossings(
                    flatten_svg_path(a["d"]), paths["peer"], min_angle=0, endpoint_margin=0)]
                crossing_recovered = any(math.hypot(p.x-g.x, p.y-g.y) <= 12 for p in crosses for g in gold_crossings)
                row = dict(prediction_sha256=report["prediction_sha256"],
                           added=[[a["source"], a["target"]] for a in added],
                           false_additions=len(added) - int(condition == "deleted" and bool(matches)),
                           seconds=round(time.monotonic() - start, 3))
                if condition == "deleted":
                    row.update(reaches_both_nodes=reaches_both_nodes(report, paths["removed"], case["target"]),
                               recovered=bool(matches), crossing_recovered=crossing_recovered,
                               stages=report["stages"], target_evidence=target_evidence(report, paths["removed"]))
                result.setdefault(mode, {})[condition] = row
    return result


def summary(rows):
    result = {}
    for mode in MODES:
        result[mode] = dict(diagrams=len(rows),
            reaches_both_nodes=sum(r[mode]["deleted"]["reaches_both_nodes"] for r in rows),
            correct_edges=sum(r[mode]["deleted"]["recovered"] for r in rows),
            correct_crossings=sum(r[mode]["deleted"]["crossing_recovered"] for r in rows),
            false_added_deleted=sum(r[mode]["deleted"]["false_additions"] for r in rows),
            false_added_intact=sum(r[mode]["intact"]["false_additions"] for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("screening", type=Path)
    choose.add_argument("manifest", type=Path)
    choose.add_argument("--exclude", type=Path, nargs="+", required=True)
    choose.add_argument("--count", type=int, default=12)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("screening", type=Path)
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "select":
        if args.count < 1:
            parser.error("--count must be positive")
        if args.manifest.exists():
            parser.error("Choose a new manifest path to lock a new experiment")
        write(args.manifest, select(args.screening, args.exclude, args.count))
        return
    samples = []
    sources = ("recover_arrows", "recovery_inputs", "recovery_native", "recovery_trace", "recovery_endpoints")
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
                     for name in sources}
    for case in read(args.manifest)["samples"]:
        samples.append(evaluate_case(case, args.screening))
        print(case["source"], json.dumps(summary(samples)), flush=True)
    write(args.out, dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        method_source_sha256=source_hashes, summary=summary(samples), samples=samples))


if __name__ == "__main__":
    main()
