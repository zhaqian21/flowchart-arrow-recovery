"""Screen a FlowGen Graphviz DOT file or directory for independent crossing arrows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from crossing_geometry import flatten_svg_path, proper_crossings


SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def tag(name):
    return "{%s}%s" % (SVG, name)


@dataclass
class Shaft:
    info: dict
    endpoints: frozenset
    points: list
    bounds: tuple


def named_shafts(graph):
    nodes = {}
    for group in graph.iter(tag("g")):
        if group.get("class") == "node":
            title = group.findtext(tag("title"))
            label = " ".join(t.text for t in group.iter(tag("text")) if t.text).strip()
            if title and label:
                nodes[title] = label

    shafts = []
    for group in graph.iter(tag("g")):
        if group.get("class") != "edge":
            continue
        tail, arrow, head = (group.findtext(tag("title")) or "").partition("->")
        if not arrow or tail == head or tail not in nodes or head not in nodes:
            continue
        for path in group.iter(tag("path")):
            if path.get("stroke") in (None, "none") or path.get("fill") != "none":
                continue
            points = flatten_svg_path(path.attrib["d"])
            xs, ys = zip(*points)
            info = dict(id=group.get("id"), tail=tail, head=head,
                        tail_label=nodes[tail], head_label=nodes[head],
                        stroke=path.get("stroke"), dash=path.get("stroke-dasharray"))
            shafts.append(Shaft(info, frozenset((tail, head)), points,
                                (min(xs), min(ys), max(xs), max(ys))))
    return shafts


def find_hits(graph, min_angle, endpoint_margin):
    hits = []
    for a, b in combinations(named_shafts(graph), 2):
        if not a.endpoints.isdisjoint(b.endpoints):
            continue
        x0, y0, x1, y1 = a.bounds
        u0, v0, u1, v1 = b.bounds
        if x1 < u0 or u1 < x0 or y1 < v0 or v1 < y0:
            continue
        for hit in proper_crossings(a.points, b.points, min_angle=min_angle,
                                    endpoint_margin=endpoint_margin):
            hits.append(dict(number=len(hits) + 1, edges=[a.info, b.info],
                             x=round(hit.x, 2), y=round(hit.y, 2),
                             angle_deg=round(hit.angle, 1)))
    return hits


def write_overlay(root, graph, hits, destination):
    overlay = ET.SubElement(graph, tag("g"), {"class": "crossing-review"})
    for hit in hits:
        x, y = hit["x"], hit["y"]
        ET.SubElement(overlay, tag("circle"), cx=str(x), cy=str(y), r="7",
                      fill="none", stroke="#a50085", attrib={"stroke-width": "1.5"})
        label = ET.SubElement(overlay, tag("text"), x=str(x + 8), y=str(y - 5),
                              fill="#a50085", attrib={"font-size": "10", "font-weight": "bold"})
        label.text = str(hit["number"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)


def process_file(file, base, args):
    relative = file.relative_to(base)
    result = subprocess.run([args.dot, "-Tsvg", str(file.resolve())], capture_output=True)
    if result.returncode:
        raise ValueError("%s: %s" % (relative, result.stderr.decode(errors="replace")))
    root = ET.fromstring(result.stdout)
    graph = root.find(".//" + tag("g") + "[@class='graph']")
    if graph is None:
        raise ValueError("%s: no Graphviz graph group" % relative)
    hits = find_hits(graph, args.min_angle, args.endpoint_margin)
    row = dict(source=relative.as_posix(), crossings=hits)
    if hits and args.review_svg:
        layout = Path("layout") / relative.with_suffix(".svg")
        review = Path("review") / relative.with_suffix(".svg")
        (args.out / layout).parent.mkdir(parents=True, exist_ok=True)
        (args.out / layout).write_bytes(result.stdout)
        write_overlay(root, graph, hits, args.out / review)
        row.update(layout_svg=layout.as_posix(), review_svg=review.as_posix())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one FlowGen .dot file or a directory of .dot files")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--dot", default="dot", help="Graphviz dot executable")
    parser.add_argument("--min-angle", type=float, default=8.0, metavar="DEGREES")
    parser.add_argument("--endpoint-margin", type=float, default=4.0, metavar="POINTS")
    parser.add_argument("--review-svg", action="store_true", help="save clean and numbered SVGs for candidates")
    args = parser.parse_args()
    if not (0 <= args.min_angle < 90) or not (args.endpoint_margin >= 0):
        parser.error("use an angle in [0, 90) and a nonnegative margin")
    base = args.input if args.input.is_dir() else args.input.parent
    files = sorted(base.rglob("*.dot")) if args.input.is_dir() else [args.input]
    if not files or any(not f.is_file() or f.suffix.lower() != ".dot" for f in files):
        parser.error("provide an existing .dot file or a directory containing .dot files")

    try:
        version = subprocess.run([args.dot, "-V"], capture_output=True, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        parser.error("could not launch Graphviz; install dot or set --dot: %s" % exc)
    report = dict(graphviz=(version.stderr or version.stdout).decode().strip(),
                  coordinate_system="SVG graph group, before its transform (not original PNG pixels)",
                  min_angle_deg=args.min_angle, endpoint_margin_pt=args.endpoint_margin,
                  samples=[])
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            report["samples"] = list(pool.map(lambda f: process_file(f, base, args), files))
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.exit(1, "Screening failed: %s\n" % exc)
    manifest = args.out / "crossings.json"
    with manifest.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    count = sum(bool(s["crossings"]) for s in report["samples"])
    print(f"{count}/{len(files)} diagrams have crossing candidates. Report: {manifest}")


if __name__ == "__main__":
    main()
