"""Paired deletion / intact controls on topology-disjoint FlowGen layouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import networkx as nx
import resvg_py
from svgelements import Matrix, Point

from crossing_geometry import flatten_svg_path, proper_crossings


NS = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", NS[1:-1])
PILOT = {"graphviz_2.dot", "graphviz_18.dot", "graphviz_28.dot"}


def order(key):
    return hashlib.sha256(("flowgen-dashed-audit-v1/" + key).encode()).hexdigest()


def topology(root):
    # Ignore rendered coordinates, node labels, color and layout. Grouping by
    # this invariant can also conservatively exclude graphs with the same hash.
    graph = nx.DiGraph()
    for g in root.iter(NS + "g"):
        name = g.findtext(NS + "title", default="")
        if g.get("class") == "node":
            graph.add_node(name)
        elif g.get("class") == "edge" and "->" in name:
            graph.add_edge(*name.split("->", 1))
    return nx.weisfeiler_lehman_graph_hash(graph, iterations=5)


def select_cases(screening, count, *, excluded_families=(), order_key=order):
    rows = json.loads((screening/"crossings.json").read_text(encoding="utf-8"))["samples"]
    layouts = {r["source"]: screening/r["layout_svg"] for r in rows if r.get("layout_svg")}
    seen = {topology(ET.parse(layouts[p]).getroot()) for p in PILOT}
    seen.update(excluded_families)
    choices = []
    for row in sorted(rows, key=lambda r: order_key(r["source"])):
        source = row["source"]
        if source not in layouts or source in PILOT:
            continue
        pairs = [(edge, other) for c in row["crossings"]
                 for edge, other in (c["edges"], c["edges"][::-1]) if edge["dash"]]
        if not pairs:
            continue
        svg = layouts[source]
        family = topology(ET.parse(svg).getroot())
        if family in seen:
            continue
        seen.add(family)
        edge, peer = min(pairs, key=lambda pair: order_key(source+"/"+pair[0]["id"]+"/"+pair[1]["id"]))
        choices.append(dict(source=source, layout=row["layout_svg"], layout_sha256=hashlib.sha256(svg.read_bytes()).hexdigest(),
                            family=family, removed=edge["id"], peer=peer["id"],
                            target=[edge["tail_label"], edge["head_label"]]))
        if len(choices) == count:
            break
    if len(choices) < count:
        raise ValueError(f"Requested {count} distinct eligible layouts, found {len(choices)}")
    return choices


def square_layout(svg, case):
    if hashlib.sha256(svg).hexdigest() != case["layout_sha256"]:
        raise ValueError("Layout content changed since split selection: " + case["source"])
    root = ET.fromstring(svg)
    x, y, w, h = map(float, root.attrib["viewBox"].split())
    graph = root.find(".//" + NS + "g[@class='graph']")
    s = 1024/max(w,h)
    transform = f"translate({(1024-w*s)/2} {(1024-h*s)/2}) scale({s}) translate({-x} {-y}) " + graph.get("transform", "")
    graph.set("transform", transform)
    root.attrib.update(width="1024", height="1024", viewBox="0 0 1024 1024")
    orig = ET.tostring(root, encoding="unicode")
    paths = {}
    for key in ("removed", "peer"):
        group = graph.find(f"{NS}g[@id='{case[key]}']")
        matrix = Matrix(transform)
        paths[key] = [tuple(Point(*p) * matrix) for p in flatten_svg_path(group.find(NS+"path").get("d"))]
        if key == "removed":
            graph.remove(group)
    return orig, ET.tostring(root, encoding="unicode"), paths


def run_case(case, screening):
    from recover_arrows import recover
    orig, defect, paths = square_layout((screening/case["layout"]).read_bytes(), case)
    gold_hits = proper_crossings(paths["removed"], paths["peer"], min_angle=0, endpoint_margin=0)
    if not gold_hits:
        raise ValueError("Reference crossing lost in normalization: " + case["source"])
    result = {"source":case["source"], "target":case["target"]}
    # Negative control closer to a generated SVG: keep every edge, but shift
    # each whole edge group (including its head) in a different direction.
    jitter = ET.fromstring(orig)
    graph = jitter.find(".//" + NS + "g[@class='graph']")
    matrix = Matrix(graph.attrib["transform"])
    scale = math.hypot(matrix.a, matrix.b)
    for group in graph.findall(NS + "g[@class='edge']"):
        seed = int(order(case["source"]+"/"+group.attrib["id"])[:8], 16)
        angle = 2 * math.pi * seed / 2**32
        shift = (2 + seed % 4) / scale
        group.set("transform", f"translate({shift*math.cos(angle)} {shift*math.sin(angle)}) "
                  + group.get("transform", ""))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        png = directory/"input.png"
        png.write_bytes(resvg_py.svg_to_bytes(svg_string=orig, zoom=2, background="#ffffff"))
        svg = directory/"prediction.svg"
        for label, markup in [("deleted", defect), ("intact", orig),
                              ("layout_drift", ET.tostring(jitter, encoding="unicode"))]:
            svg.write_text(markup, encoding="utf-8")
            _, report = recover(png, svg, method="v1")
            added = [[a["source"],a["target"]] for a in report["added"]]
            hit = label == "deleted" and case["target"] in added
            distances = []
            for arrow in report["added"]:
                if hit and [arrow["source"], arrow["target"]] == case["target"]:
                    for cross in proper_crossings(flatten_svg_path(arrow["d"]), paths["peer"], min_angle=0, endpoint_margin=0):
                        distances.extend(math.hypot(cross.x-g.x,cross.y-g.y) for g in gold_hits)
            result[label] = dict(added=added, target_recovered=hit,
                                 target_crossing_recovered=bool(distances and min(distances) <= 12),
                                 false_additions=len(added)-int(hit))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "evaluate"])
    parser.add_argument("screening", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "select":
        data = select_cases(args.screening,args.count)
        dest = args.manifest
    else:
        if args.out is None:
            parser.error("evaluate requires --out")
        data = [run_case(c,args.screening) for c in json.loads(args.manifest.read_text(encoding="utf-8"))]
        dest = args.out
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
