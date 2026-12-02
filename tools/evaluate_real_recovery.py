"""Prepare and score paired manual audits of archived PNG → SVG predictions.

prepare writes original shaft suggestions, two repaired SVGs and a review.json
per diagram. Inspect the original prediction and record each target shaft in
review.json before reviewing additions. Use a suggested original shaft number
or supply a manually traced shaft_d in the root SVG coordinate frame. Check
both endpoints and the visible arrowhead. For each addition inspect its actual
geometry against the original prediction and the reference graph. See
protocol.txt in the audit directory for the fields and available decisions.
score reads these decisions; unreviewed items remain unresolved.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata
import xml.etree.ElementTree as ET

import cv2

from crossing_geometry import flatten_svg_path, proper_crossings
from recovery_inputs import _layout
from screen_crossings import tag


METHODS = ("v1", "v2")
FAILURES = ("missing_shaft", "wrong_direction", "wrong_nodes", "missing_arrowhead", "partial_shaft")
ADDITIONS = ("correct_new", "duplicate", "wrong", "unresolved")
PROTOCOL = """Work on one sample directory at a time. evidence.json contains the reference edge
IDs, candidate original shafts (in the root SVG coordinate frame), and the
repair paths. Edit only review.json. Original PNGs and predictions retain
their input filenames. Review the original first, before viewing either repair.

For each target check source, destination and visible direction in the original
SVG against the input and reference numbered crossing. Set status to present,
missing_shaft (whole shaft absent), partial_shaft, wrong_direction, wrong_nodes,
missing_arrowhead or unresolved. Inspect raw SVG paths when suggestions are
empty, ambiguous or sit at the wrong node. For present, enter the 1-based
shaft number from the catalog OR a traced single open shaft_d in root SVG
coordinates (apply transforms). Use note to identify what you saw.

Inspect every added path in v1.svg and v2.svg. Verify its direction and actual
endpoints in the rendered diagram. Mark correct_new for a reference edge absent
in the original and newly correct, duplicate for an already present connection,
wrong for a spurious directed connection, or unresolved. For correct_new or
duplicate enter the reference_edge ID from the full reference edge list. Count
a second copy of an edge in the same repair as duplicate. Use note for evidence.

Score computes crossing-pair recovery from inspected centerlines in SVG space,
requiring both directed edges and a transverse interior intersection. The
geometry metric tests crossing existence for that pair, not its exact position.
Unreviewed additions leave potentially affected targets unresolved. With
missing archives, prepare again after they arrive. With replacement archives
or changed recovery code, use a fresh audit directory.
"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(label):
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def ground_truth(case, screening, row):
    layout = screening / case["layout"]
    if digest(layout) != case["layout_sha256"] or len(row["crossings"]) != case["target_crossings"]:
        raise ValueError(f"Reference layout or crossing count changed for {case['source']}")
    root = ET.parse(layout).getroot()
    groups = list(root.iter(tag("g")))
    nodes = {g.findtext(tag("title")): " ".join("".join(t.itertext()) for t in g.iter(tag("text")))
             for g in groups if g.get("class") == "node"}
    edges = {}
    for g in groups:
        if g.get("class") != "edge":
            continue
        tail, head = g.findtext(tag("title")).split("->", 1)
        edges[g.attrib["id"]] = dict(node_ids=[tail, head], labels=[nodes[tail], nodes[head]])
    pairs = [tuple(sorted(e["id"] for e in crossing["edges"])) for crossing in row["crossings"]]
    for crossing in row["crossings"]:
        for edge in crossing["edges"]:
            if edges[edge["id"]]["node_ids"] != [edge["tail"], edge["head"]]:
                raise ValueError("Crossing annotation and reference layout disagree")
    return dict(edges=edges, pairs=[list(p) for p in dict.fromkeys(pairs)])


def shaft_catalog(prediction):
    # Suggestions are never verdicts. Only label a port if one nearby boundary
    # is clearly closer; ambiguous spatial association stays available for review.
    nodes, paths = _layout(ET.parse(prediction).getroot(), 1., (0., 0.))

    def port(point):
        options = sorted((abs(cv2.pointPolygonTest(n.contour, tuple(map(float, point)), True)), n.label)
                         for n in nodes)
        if options and options[0][0] <= 10 and (len(options) == 1 or options[1][0] - options[0][0] >= 2):
            return normalized(options[0][1])
        return None

    catalog = []
    for number, path in enumerate(paths, 1):
        points = cv2.approxPolyDP(path, .20, False).reshape(-1, 2)
        catalog.append(dict(number=number, ports=[port(path[0]), port(path[-1])],
                            points=[[round(float(x), 3), round(float(y), 3)] for x, y in points]))
    return catalog


def pending_review(evidence, evidence_hash):
    targets = sorted({key for pair in evidence["reference"]["pairs"] for key in pair})
    original = {}
    for key in targets:
        names = [normalized(s) for s in evidence["reference"]["edges"][key]["labels"]]
        hints = [s["number"] for s in evidence["catalog"] if s["ports"] == names]
        original[key] = dict(labels=evidence["reference"]["edges"][key]["labels"], suggested_shafts=hints,
                             status="unresolved", shaft=None, shaft_d=None, note="")
    additions = {m: [dict(status="unresolved", reference_edge=None, note="") for _ in evidence["added"][m]]
                 for m in METHODS}
    return dict(evidence_sha256=evidence_hash, original=original, additions=additions)


def audit_sample(args, case, row, prepare, method_hashes):
    import recover_arrows
    stem = Path(case["source"]).stem
    image = args.images / (stem + ".png")
    prediction = args.predictions / (stem + ".svg")
    directory = args.audit / stem
    ref = ground_truth(case, args.screening, row)
    targets = {key for pair in ref["pairs"] for key in pair}
    pending = dict(archive_status="missing", missing_files=[], target_edges=len(targets),
                   target_pairs=len(ref["pairs"]))
    for path in (image, prediction):
        if not path.is_file():
            pending["missing_files"].append(path.name)
    if pending["missing_files"]:
        if args.jobs and image.is_file() and not prediction.is_file():
            ledger = args.jobs / (stem + ".json")
            if ledger.is_file():
                job = read_json(ledger)
                if job["source"] != case["source"] or job["input_sha256"] != digest(image):
                    raise ValueError(f"{stem}: job ledger does not match the evaluation input")
                if job["state"] in {"error", "cancelled"}:
                    return dict(pending, archive_status="generation_" + job["state"],
                                output_tokens=job.get("output_tokens"), service_error=job.get("error"))
        return pending
    identity = dict(source=case["source"], png_sha256=digest(image), prediction_sha256=digest(prediction),
                    layout_sha256=case["layout_sha256"], manifest_sha256=digest(args.manifest),
                    method_source_sha256=method_hashes)
    evidence_file = directory / "evidence.json"
    review_file = directory / "review.json"
    if not evidence_file.exists():
        if not prepare:
            return dict(pending, archive_status="awaiting_preparation")
        directory.mkdir(parents=True, exist_ok=True)
        evidence = dict(identity=identity, reference=ref, catalog=shaft_catalog(prediction),
                        added={}, repaired_sha256={})
        for method in METHODS:
            result, report = recover_arrows.recover(image, prediction, method=method)
            repaired = directory / (method + ".svg")
            repaired.write_bytes(result)
            evidence["repaired_sha256"][method] = digest(repaired)
            evidence["added"][method] = [{k: a[k] for k in ("source", "target", "d")} for a in report["added"]]
        write_json(evidence_file, evidence)
    evidence = read_json(evidence_file)
    if evidence["identity"] != identity or evidence["reference"] != ref:
        raise ValueError(f"{stem}: inputs, reference or recovery code changed; use a fresh audit directory")
    for method in METHODS:
        if digest(directory / (method + ".svg")) != evidence["repaired_sha256"][method]:
            raise ValueError(f"{stem}: repaired {method} artifact changed")
    evidence_hash = digest(evidence_file)
    if not review_file.exists() and prepare:
        write_json(review_file, pending_review(evidence, evidence_hash))
    review = read_json(review_file)
    if review["evidence_sha256"] != evidence_hash:
        raise ValueError(stem + ": review refers to different evidence")
    reviewed_edges = {}
    for key, annotation in review["original"].items():
        reviewed_edges[key] = {field: annotation[field] for field in ("labels", "status", "note", "shaft", "shaft_d")
                               if annotation.get(field) is not None}
    return dict(archive_status="available", png_sha256=identity["png_sha256"],
                prediction_sha256=identity["prediction_sha256"], repaired_sha256=evidence["repaired_sha256"],
                original_audit=reviewed_edges, additions_audit=review["additions"], **score_review(evidence, review))


def score_review(evidence, review):
    ref = evidence["reference"]
    targets = {key for pair in ref["pairs"] for key in pair}
    if set(review["original"]) != targets:
        raise ValueError("Review must retain one record per target directed edge")
    catalog = {s["number"]: s["points"] for s in evidence["catalog"]}
    original = {}
    for key, edge in review["original"].items():
        status = edge["status"]
        if status not in ("unresolved", "present", *FAILURES) or (status != "unresolved" and not edge["note"].strip()):
            raise ValueError(f"{key}: invalid original decision or missing audit note")
        if status == "present":
            if bool(edge["shaft"]) == bool(edge["shaft_d"]):
                raise ValueError(f"{key}: record one catalog shaft or one manually traced shaft_d")
            path = flatten_svg_path(edge["shaft_d"]) if edge["shaft_d"] else catalog[edge["shaft"]]
            if len(path) < 2:
                raise ValueError(f"{key}: shaft must have at least two distinct vertices")
            original[key] = path
        else:
            original[key] = None if status == "unresolved" else []
    decisions = {k: e["status"] for k, e in review["original"].items()}
    methods = {}
    for method in ("original", *METHODS):
        paths = original.copy()
        added = [] if method == "original" else evidence["added"][method]
        votes = [] if method == "original" else review["additions"][method]
        if len(added) != len(votes):
            raise ValueError(f"{method}: review must retain one decision for every added path")
        new_edges = set()
        categories = Counter()
        for arrow, vote in zip(added, votes):
            status, key = vote["status"], vote["reference_edge"]
            if status not in ADDITIONS or (status != "unresolved" and not vote["note"].strip()):
                raise ValueError(f"{method}: invalid addition decision or missing audit note")
            if status in ("duplicate", "correct_new") and key not in ref["edges"]:
                raise ValueError(f"{method}: a real added or duplicated edge needs a reference ID")
            if status == "correct_new":
                if key in new_edges or original.get(key) or (key in original and original[key] is None):
                    raise ValueError(f"{method}: review original or duplicate status for {key}")
                new_edges.add(key)
                if key in paths:
                    paths[key] = flatten_svg_path(arrow["d"])
            categories[status] += 1
        if categories["unresolved"]:
            paths = {k: path or None for k, path in paths.items()}
        pair_results = []
        for a, b in ref["pairs"]:
            if paths[a] == [] or paths[b] == []:
                value = False
            elif paths[a] is None or paths[b] is None:
                value = None
            else:
                value = bool(proper_crossings(paths[a], paths[b]))
            pair_results.append(value)
        methods[method] = dict(target_edges={k: None if p is None else bool(p) for k, p in paths.items()},
                               crossing_pairs=pair_results,
                               additions={s: categories[s] for s in ADDITIONS})
    return dict(target_edges=len(targets), target_pairs=len(ref["pairs"]), pairs=ref["pairs"],
                original_decisions=decisions, methods=methods)


def summarize(samples):
    total_edges = sum(s["target_edges"] for s in samples)
    total_pairs = sum(s["target_pairs"] for s in samples)
    available = [s for s in samples if s["archive_status"] == "available"]
    original_status = Counter(v for s in available for v in s["original_decisions"].values())
    missing_shaft = original_status["missing_shaft"]
    known_edges = sum(sum(v != "unresolved" for v in s["original_decisions"].values()) for s in available)
    available_edges = sum(s["target_edges"] for s in available)
    available_pairs = sum(s["target_pairs"] for s in available)
    result = dict(diagrams=len(samples), prepared=len(available), target_edges=total_edges, target_pairs=total_pairs,
                  archive_status_counts=dict(Counter(s["archive_status"] for s in samples)),
                  original_edge_status_on_valid_svgs=dict(original_status),
                  evaluable_target_edges=available_edges, evaluable_target_pairs=available_pairs,
                  missing_shaft_rate_on_valid_svgs=(missing_shaft / available_edges
                      if known_edges == available_edges and available_edges else None),
                  original_whole_shaft_missing=missing_shaft, original_edges_reviewed=known_edges,
                  original_whole_shaft_missing_rate=missing_shaft / total_edges if known_edges == total_edges and total_edges else None,
                  methods={})
    for method in ("original", *METHODS):
        records = [s["methods"][method] for s in available]
        edges = [v for r in records for v in r["target_edges"].values()]
        pairs = [v for r in records for v in r["crossing_pairs"]]
        counts = {key: sum(r["additions"][key] for r in records) for key in ADDITIONS}
        missing_outcomes = [s["methods"][method]["target_edges"][k] for s in available
                            for k, decision in s["original_decisions"].items() if decision == "missing_shaft"]
        result["methods"][method] = dict(edges_present=edges.count(True), edges_absent=edges.count(False),
            edges_unresolved=total_edges-edges.count(True)-edges.count(False),
            pairs_complete=pairs.count(True), pairs_incomplete=pairs.count(False),
            pairs_unresolved=total_pairs-pairs.count(True)-pairs.count(False), additions=counts,
            confirmed_missing_shafts_recovered=missing_outcomes.count(True),
            confirmed_missing_shafts_unresolved=missing_outcomes.count(None),
            false_additions_confirmed=counts["wrong"] + counts["duplicate"],
            additions_audited_on_valid_svgs=bool(available) and not counts["unresolved"],
            additions_fully_audited=len(available) == len(samples) and not counts["unresolved"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score"))
    for key in ("manifest", "screening", "images", "predictions", "audit"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--jobs", type=Path, help="Optional Studio job ledgers to distinguish generation errors from missing files")
    p.add_argument("--out", type=Path, help="Required for score")
    args = p.parse_args()
    if args.action == "score" and args.out is None:
        p.error("score requires --out")
    if args.action == "prepare":
        args.audit.mkdir(parents=True, exist_ok=True)
        (args.audit / "protocol.txt").write_text(PROTOCOL, encoding="utf-8")
    manifest = read_json(args.manifest)
    rows = {s["source"]: s for s in read_json(args.screening / "crossings.json")["samples"]}
    method_hashes = {name: digest(Path(__file__).with_name(name + ".py"))
                     for name in ("recover_arrows", "recovery_inputs", "recovery_trace", "recovery_endpoints")}
    samples = []
    for case in manifest["samples"]:
        sample = audit_sample(args, case, rows[case["source"]], args.action == "prepare", method_hashes)
        samples.append(dict(source=case["source"], stratum=case["stratum"], **sample))
    total = summarize(samples)
    if args.out is not None:
        strata = {name: summarize([s for s in samples if s["stratum"] == name]) for name in manifest["quotas"]}
        write_json(args.out, dict(manifest_sha256=digest(args.manifest), total=total, strata=strata, samples=samples))
    print(f"{total['prepared']}/{total['diagrams']} archives ready; {total['original_edges_reviewed']}/{total['target_edges']} original directed edges adjudicated")


if __name__ == "__main__":
    main()
