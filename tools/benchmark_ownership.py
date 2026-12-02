"""Paired evaluation of native-stroke ownership deduplication with unchanged nodes."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from benchmark_native import native_png, reaches_both_nodes
from benchmark_recovery import square_layout, select_cases, NS
from diagnose_recovery import read, write
from recover_arrows import recover, atomic_write
from screen_crossings import named_shafts


VARIANTS = {"baseline": {}, "ownership": {"stroke_dedup": True}}
SEED = "flowgen-stroke-ownership-v1/"


def method_hashes():
    names = ["recover_arrows", "recovery_inputs", "recovery_native", "recovery_trace",
             "recovery_endpoints", "recovery_guards", "recovery_ownership"]
    paths = {Path(__file__).with_name(name + ".py") for name in names}
    return {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def select(screening, excluded, count):
    families, hashes = set(), {}
    for path in excluded:
        data = read(path)
        families.update(c["family"] for c in (data if isinstance(data, list) else data["samples"]))
        hashes[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    samples = select_cases(screening, count, excluded_families=families,
                           order_key=lambda source: hashlib.sha256((SEED + source).encode()).hexdigest())
    return dict(seed=SEED, excluded_manifest_sha256=hashes, samples=samples)


def pending_count(report):
    return int(report["stages"].get("deferred_duplicates", 0))


def evaluate_case(case, screening):
    raw = (screening / case["layout"]).read_bytes()
    original, deleted, paths = square_layout(raw, case)
    graph = ET.fromstring(original).find(".//" + NS + "g[@class='graph']")
    reference = {(s.info["tail_label"], s.info["head_label"]) for s in named_shafts(graph)}
    source = native_png(raw)
    result = dict(source=case["source"], target=case["target"],
                  layout_sha256=case["layout_sha256"], input_sha256=hashlib.sha256(source).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        png, svg = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
        png.write_bytes(source)
        for condition, markup in (("deleted", deleted), ("intact", original)):
            svg.write_text(markup, encoding="utf-8")
            for name, flags in VARIANTS.items():
                _, report = recover(png, svg, extraction="native", trace_geometry=condition == "deleted", **flags)
                available = set(reference)
                if condition == "deleted":
                    available.discard(tuple(case["target"]))
                categories, added = [], []
                for arrow in report["added"]:
                    pair = (arrow["source"], arrow["target"])
                    category = "wrong"
                    if pair in available:
                        category = "duplicate"
                    elif pair in reference:
                        category = "correct"
                        available.add(pair)
                    categories.append(category)
                    added.append(list(pair))
                row = dict(added=added, categories=categories, correct=categories.count("correct"),
                           wrong=categories.count("wrong"), duplicate=categories.count("duplicate"),
                           pending=pending_count(report), prediction_sha256=report["prediction_sha256"])
                if condition == "deleted":
                    row.update(recovered=case["target"] in added,
                               reaches_both_nodes=reaches_both_nodes(report, paths["removed"], case["target"]))
                result.setdefault(name, {})[condition] = row
    return result


def summary(samples):
    return {v: dict(diagrams=len(samples),
                   correct_edges=sum(s[v]["deleted"]["recovered"] for s in samples),
                   reaches_both_nodes=sum(s[v]["deleted"]["reaches_both_nodes"] for s in samples),
                   correct_edges_lost=sum(s["baseline"]["deleted"]["recovered"] and not s[v]["deleted"]["recovered"] for s in samples),
                   correct_edges_gained=sum(not s["baseline"]["deleted"]["recovered"] and s[v]["deleted"]["recovered"] for s in samples),
                   wrong=sum(s[v][c]["wrong"] for s in samples for c in ("deleted", "intact")),
                   duplicate=sum(s[v][c]["duplicate"] for s in samples for c in ("deleted", "intact")),
                   pending=sum(s[v][c]["pending"] for s in samples for c in ("deleted", "intact")))
            for v in VARIANTS}


def evaluate_outputs(archive, sources, out):
    rows = []
    hashes = method_hashes()
    for source in sources:
        png, svg = archive / "images" / (source + ".png"), archive / "predictions" / (source + ".svg")
        row = dict(source=source, variants={})
        for name, flags in VARIANTS.items():
            result, report = recover(png, svg, extraction="native", trace_geometry=True, **flags)
            stem = out / (source + "-" + name)
            atomic_write(stem.with_suffix(".svg"), result)
            write(stem.with_suffix(".json"), report)
            row["variants"][name] = dict(input_sha256=report["input_sha256"],
                                         prediction_sha256=report["prediction_sha256"],
                                         added=[[a["source"], a["target"]] for a in report["added"]],
                                         pending=pending_count(report), skipped_duplicates=report["skipped_duplicates"])
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if hashes != method_hashes():
        raise RuntimeError("Method source changed during evaluation")
    write(out / "summary.json", dict(scope="Known archived model outputs; each added path requires spatial adjudication.",
                                     method_source_sha256=hashes, samples=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    choose = sub.add_parser("select")
    choose.add_argument("screening", type=Path)
    choose.add_argument("manifest", type=Path)
    choose.add_argument("--exclude", type=Path, nargs="+", required=True)
    choose.add_argument("--count", type=int, default=12)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("screening", type=Path)
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    outputs = sub.add_parser("outputs")
    outputs.add_argument("archive", type=Path)
    outputs.add_argument("--sources", nargs="+", required=True)
    outputs.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "select":
        if args.count < 1 or args.manifest.exists():
            parser.error("Use a positive count and a new manifest path")
        write(args.manifest, select(args.screening, args.exclude, args.count))
    elif args.action == "outputs":
        evaluate_outputs(args.archive, args.sources, args.out)
    else:
        hashes, results = method_hashes(), []
        for case in read(args.manifest)["samples"]:
            results.append(evaluate_case(case, args.screening))
            print(case["source"], json.dumps(summary(results)), flush=True)
        if hashes != method_hashes():
            raise RuntimeError("Method source changed during evaluation")
        write(args.out, dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                            method_source_sha256=hashes, summary=summary(results), samples=results))


if __name__ == "__main__":
    main()
