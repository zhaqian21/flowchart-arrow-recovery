"""Full-diagram directed-edge scores and paired endpoint matches for crossing arrows.

Fairly extracts directed edges from ANY upstream SVG by supporting:
  1. Inline marker-end / marker-start / style attributes;
  2. <style> CSS class/element rules defining marker-end / marker-start (e.g., gpt-6.2-sol);
  3. Separate small arrowhead <polygon>/<path> touching one end of an open shaft (e.g., Graphviz/Unlimited-SVG).

Matches predicted directed edges 1-to-1 against reference annotations (reserve-annotations/)
in native PNG pixel coordinates and evaluates:
  - Directed Edge Precision, Recall, F1 (micro across all 60 diagrams)
  - Reversed Edge Count
  - Crossing Edge Recall (out of 2 * N_crossings) and Complete Crossings (both edges matched)

This spatial metric checks endpoint compatibility, not the interior route through a crossing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import svgelements as se

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_spatial_gt import (
    _edge_tip_and_boxes, _parse_svg_path_points, _point_to_bbox_dist, _svg_viewport,
    reference_edge_id,
)
from recovery_arrowhead_net import fit_native_transform
from recovery_inputs import _shape_path, _tag


def _parse_css_markers(root: ET.Element) -> list[tuple[list[str], dict[str, str]]]:
    """Parse simple CSS rules in <style> blocks that specify marker-end / marker-start."""
    rules = []
    for el in root.iter():
        if _tag(el) != "style":
            continue
        css = "".join(el.itertext())
        # Remove comments
        css = re.sub(r"/\*[\s\S]*?\*/", "", css)
        for sel_block, body in re.findall(r"([^{}]+)\{([^{}]+)\}", css):
            props = {}
            for decl in body.split(";"):
                if ":" in decl:
                    k, v = decl.split(":", 1)
                    k = k.strip().lower()
                    if k in ("marker-end", "marker-start", "marker"):
                        props[k] = v.strip()
            if not props:
                continue
            for sel in sel_block.split(","):
                tokens = [t.strip() for t in sel.strip().split() if t.strip()]
                if tokens:
                    rules.append((tokens, props))
    return rules


def _matches_selector_token(el: ET.Element, token: str) -> bool:
    name = _tag(el)
    classes = set(el.get("class", "").split())
    eid = el.get("id", "")
    # Split compound token like path.purple.dashed or .salmon
    m_tag = re.match(r"^([a-zA-Z_][\w-]*)?", token)
    req_tag = m_tag.group(1) if m_tag and m_tag.group(1) else None
    req_classes = re.findall(r"\.([\w-]+)", token)
    req_ids = re.findall(r"#([\w-]+)", token)
    if req_tag and req_tag != name:
        return False
    if any(c not in classes for c in req_classes):
        return False
    if any(i != eid for i in req_ids):
        return False
    return bool(req_tag or req_classes or req_ids)


def _css_props_for_element(ancestors: list[ET.Element], rules: list[tuple[list[str], dict[str, str]]]) -> dict[str, str]:
    el = ancestors[-1]
    out = {}
    for tokens, props in rules:
        if not _matches_selector_token(el, tokens[-1]):
            continue
        if len(tokens) == 1:
            out.update(props)
            continue
        # Descendant match: earlier tokens must match earlier ancestors in order
        ai = len(ancestors) - 2
        ti = len(tokens) - 2
        while ai >= 0 and ti >= 0:
            if _matches_selector_token(ancestors[ai], tokens[ti]):
                ti -= 1
            ai -= 1
        if ti < 0:
            out.update(props)
    return out


def _path_endpoints(path: se.Path, matrix: se.Matrix) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        p = path * matrix
        p.reify()
    except Exception:
        return None
    pts = []
    for seg in p:
        if isinstance(seg, se.Move):
            if not pts:
                pts.append((seg.end.x, seg.end.y))
        else:
            if not pts and getattr(seg, "start", None) is not None:
                pts.append((seg.start.x, seg.start.y))
            if getattr(seg, "end", None) is not None:
                pts.append((seg.end.x, seg.end.y))
    if len(pts) < 2:
        return None
    a, b = np.asarray(pts[0], dtype=float), np.asarray(pts[-1], dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    if float(np.linalg.norm(b - a)) < 4.0:
        return None
    return a, b


def extract_svg_directed_edges(svg_bytes: bytes) -> tuple[tuple[float, float, float, float], list[tuple[np.ndarray, np.ndarray]]]:
    """Return (viewport, list of (p_src_svg, p_tgt_svg) directed edges)."""
    vp = _svg_viewport(svg_bytes)
    root = ET.fromstring(svg_bytes)
    css_rules = _parse_css_markers(root)
    markers = {el.get("id") for el in root.iter() if _tag(el) == "marker" and el.get("id")}

    def _has_marker(props: dict[str, str], key: str) -> bool:
        val = props.get(key, props.get("marker", ""))
        m = re.search(r"url\(\s*['\"]?#([^'\")\s]+)['\"]?\s*\)", val)
        return m is not None and (m.group(1) in markers or len(markers) == 0)

    directed: list[tuple[np.ndarray, np.ndarray]] = []
    open_shafts: list[tuple[np.ndarray, np.ndarray]] = []
    small_heads: list[tuple[np.ndarray, float]] = []  # (centroid, diag)

    def visit(el: ET.Element, matrix: se.Matrix, inherited: dict[str, str], ancestors: list[ET.Element]):
        name = _tag(el)
        if name in {"defs", "marker", "clipPath", "mask", "symbol", "style"}:
            return
        props = dict(inherited)
        props.update(_css_props_for_element(ancestors, css_rules))
        for k in ("marker-end", "marker-start", "marker", "display", "visibility"):
            if k in el.attrib:
                props[k] = el.attrib[k]
        for decl in el.get("style", "").split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                props[k.strip().lower()] = v.strip()
        if props.get("display") == "none" or props.get("visibility") == "hidden":
            return
        if "transform" in el.attrib:
            try:
                matrix = se.Matrix(el.attrib["transform"]) @ matrix
            except Exception:
                pass

        if name in {"path", "line", "polyline", "polygon"}:
            path = _shape_path(el)
            if path:
                is_closed = name == "polygon" or isinstance(path[-1], se.Close)
                if is_closed:
                    # Check if this is a small triangle/polygon arrowhead
                    try:
                        p = path * matrix
                        p.reify()
                        bbox = p.bbox()
                        if bbox is not None:
                            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                            diag = float(np.hypot(bw, bh))
                            if 3.0 <= diag <= 45.0:
                                cx = 0.5 * (bbox[0] + bbox[2])
                                cy = 0.5 * (bbox[1] + bbox[3])
                                small_heads.append((np.array([cx, cy], dtype=float), diag))
                    except Exception:
                        pass
                else:
                    ends = _path_endpoints(path, matrix)
                    if ends is not None:
                        a, b = ends
                        has_end = _has_marker(props, "marker-end")
                        has_start = _has_marker(props, "marker-start")
                        if has_end:
                            directed.append((a, b))
                        if has_start:
                            directed.append((b, a))
                        if not (has_end or has_start):
                            open_shafts.append((a, b))

        for child in el:
            visit(child, matrix, props, ancestors + [child])

    visit(root, se.Matrix(), {}, [root])

    # Pair unmarked open shafts with nearby small polygon arrowheads (e.g., Graphviz / Unlimited-SVG style)
    if open_shafts and small_heads:
        for a, b in open_shafts:
            d_a = min((float(np.linalg.norm(a - hc)) - hd for hc, hd in small_heads), default=1e9)
            d_b = min((float(np.linalg.norm(b - hc)) - hd for hc, hd in small_heads), default=1e9)
            hit_a = d_a <= 14.0
            hit_b = d_b <= 14.0
            if hit_b and not hit_a:
                directed.append((a, b))
            elif hit_a and not hit_b:
                directed.append((b, a))
    return vp, directed


def score_full_graph_batch(
    svg_edges_by_sha: dict[str, tuple[tuple, list[tuple[np.ndarray, np.ndarray]]]],
    added_by_sha: dict[str, list[dict]],
    samples: list[dict],
    annos: dict[str, dict],
    size_by_sha: dict[str, tuple[int, int]],
    crossings_by_sid: dict[str, list[tuple[str, str]]],
    *,
    tip_tol_px: float = 36.0,
    src_tol_px: float = 52.0,
) -> dict:
    total_gt_edges = 0
    total_pred_edges = 0
    total_tp = 0
    total_rev = 0
    total_crossings = 0
    complete_crossings = 0
    partial_crossings = 0
    crossing_edges_hit = 0
    total_crossing_edges = 0

    for doc in samples:
        sha = doc["image_sha256"]
        sid = doc["id"]
        anno = annos.get(sha)
        nsz = size_by_sha.get(sha)
        if not anno or not nsz:
            raise ValueError(f"Missing annotation or native PNG size for {sid}")
        gt_edges = []
        reference_ids = set()
        nodes_by_id = {n["id"]: n for n in anno.get("nodes", [])}
        for e in anno.get("edges", []):
            eid = reference_edge_id(e)
            if eid in reference_ids:
                raise ValueError(f"Duplicate reference edge {eid} in {sid}")
            reference_ids.add(eid)
            tip_pt, src_pt, src_box, tgt_box = _edge_tip_and_boxes(e, nodes_by_id)
            if tip_pt is not None:
                if src_pt is None and src_box is None and e.get("reference_scorable", True):
                    raise ValueError(f"Missing source geometry for {sid} edge {eid}")
                gt_edges.append((eid, tip_pt, src_pt, src_box))
        total_gt_edges += len(gt_edges)

        c_pairs = crossings_by_sid.get(sid, [])
        for ea, eb in c_pairs:
            if ea not in reference_ids or eb not in reference_ids:
                raise ValueError(f"Unknown crossing reference in {sid}: {ea}, {eb}")
        total_crossings += len(c_pairs)
        total_crossing_edges += 2 * len(c_pairs)

        if sha not in svg_edges_by_sha:
            continue
        vp, base_edges = svg_edges_by_sha[sha]
        x0, y0, vw, vh = vp
        scale = 2.0
        aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
        factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))

        # Combine base SVG edges + recovered added edges
        pred_pairs = list(base_edges)
        for a in added_by_sha.get(sha, []):
            pts = _parse_svg_path_points(a["d"])
            if len(pts) >= 2:
                pred_pairs.append((pts[0], pts[-1]))

        # Deduplicate near-identical predicted edges (within 10px in native coords)
        pred_nat = []
        for p_src, p_tgt in pred_pairs:
            s_nat = (np.array([(p_src[0] - x0) * scale, (p_src[1] - y0) * scale]) - offset) / factor
            t_nat = (np.array([(p_tgt[0] - x0) * scale, (p_tgt[1] - y0) * scale]) - offset) / factor
            if not any(np.linalg.norm(s_nat - ps) < 10.0 and np.linalg.norm(t_nat - pt) < 10.0 for ps, pt in pred_nat):
                pred_nat.append((s_nat, t_nat))

        total_pred_edges += len(pred_nat)
        if not pred_nat or not gt_edges:
            continue

        # 1-to-1 optimal bipartite matching between pred_nat and gt_edges
        big = 1e6
        cost = np.full((len(pred_nat), len(gt_edges)), big, dtype=float)
        for i, (ps, pt) in enumerate(pred_nat):
            for j, (eid, tip_pt, src_pt, src_box) in enumerate(gt_edges):
                d_tip = float(np.linalg.norm(pt - tip_pt))
                if d_tip > tip_tol_px:
                    continue
                d_src = 1e9
                if src_box:
                    d_src = min(d_src, _point_to_bbox_dist(ps, src_box))
                if src_pt is not None:
                    d_src = min(d_src, float(np.linalg.norm(ps - src_pt)))
                if d_src <= src_tol_px:
                    cost[i, j] = d_tip + 0.5 * d_src

        ri, ci = linear_sum_assignment(cost)
        matched_gt_ids = set()
        matched_pred_idx = set()
        for i, j in zip(ri, ci):
            if cost[i, j] < big:
                matched_gt_ids.add(gt_edges[j][0])
                matched_pred_idx.add(i)
                total_tp += 1

        # Count reversed edges among unmatched predictions
        for i, (ps, pt) in enumerate(pred_nat):
            if i in matched_pred_idx:
                continue
            for eid, tip_pt, src_pt, src_box in gt_edges:
                if float(np.linalg.norm(ps - tip_pt)) <= tip_tol_px:
                    d_src_rev = 1e9
                    if src_box:
                        d_src_rev = min(d_src_rev, _point_to_bbox_dist(pt, src_box))
                    if src_pt is not None:
                        d_src_rev = min(d_src_rev, float(np.linalg.norm(pt - src_pt)))
                    if d_src_rev <= src_tol_px:
                        total_rev += 1
                        break

        for ea, eb in c_pairs:
            ha = ea in matched_gt_ids
            hb = eb in matched_gt_ids
            if ha:
                crossing_edges_hit += 1
            if hb:
                crossing_edges_hit += 1
            if ha and hb:
                complete_crossings += 1
            elif ha or hb:
                partial_crossings += 1

    prec = total_tp / max(total_pred_edges, 1)
    rec = total_tp / max(total_gt_edges, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(
        valid_svgs=len(svg_edges_by_sha),
        gt_edges=total_gt_edges,
        pred_edges=total_pred_edges,
        TP=total_tp,
        REV=total_rev,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        crossings_total=total_crossings,
        complete_crossings=complete_crossings,
        partial_crossings=partial_crossings,
        crossing_edge_recall=round(crossing_edges_hit / max(total_crossing_edges, 1), 4),
    )


def _load_added_from_json(path: Path, cfg_name: str, upstream_filter: str | None = None) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in d.get("results", []):
        if r.get("config") != cfg_name:
            continue
        if upstream_filter is not None and r.get("upstream") != upstream_filter:
            continue
        if r.get("status") == "ok" and r.get("added"):
            out[r["sha"]] = r["added"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "reserve-full-graph-benchmark.json")
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == "reserve"]
    reserve_shas = {d["image_sha256"] for d in samples}

    size_by_sha = {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in reserve_shas:
                    with Image.open(fp) as im:
                        size_by_sha[h] = im.size

    annos = {}
    for root, _, fs in os.walk(args.repo / "experiments/reserve-annotations"):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    crossings_by_sid = {}
    with open(args.repo / "experiments/paired-validation/reserve-crossings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crossings_by_sid.setdefault(r["sample_id"], []).append((r["edge_a"], r["edge_b"]))

    # 1. Unlimited-SVG raw SVGs from reserve-60.tar.gz
    usvg_raw = {}
    with tarfile.open(args.repo / "experiments/paired-validation/reserve-60.tar.gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha in reserve_shas and svg_name in members and st.get("final_svg_valid"):
                usvg_raw[sha] = extract_svg_directed_edges(tf.extractfile(members[svg_name]).read())

    # 2. gpt-6.2-sol raw SVGs
    gpt_dir = Path(r"D:\ICME\independent-validation-data\gpt62sol-reserve-svgs")
    gpt_raw = {}
    for sha in reserve_shas:
        sp = gpt_dir / sha / "result.svg"
        if sp.exists():
            gpt_raw[sha] = extract_svg_directed_edges(sp.read_bytes())

    # 2b. gpt-4o raw SVGs
    gpt4o_dir = Path(r"D:\ICME\independent-validation-data\gpt4o-reserve-svgs")
    gpt4o_raw = {}
    for sha in reserve_shas:
        sp = gpt4o_dir / sha / "result.svg"
        if sp.exists():
            gpt4o_raw[sha] = extract_svg_directed_edges(sp.read_bytes())

    # 2c. VFIG-4B raw SVGs (He et al., 2026)
    vfig4b_dir = Path(r"D:\ICME\independent-validation-data\vfig4b-outputs\vfig4b-reserve-svgs")
    vfig4b_raw = {}
    for sha in reserve_shas:
        sp = vfig4b_dir / sha / "result.svg"
        if sp.exists():
            vfig4b_raw[sha] = extract_svg_directed_edges(sp.read_bytes())

    # 3. Qwen2.5-VL-7B raw SVGs from qwen-reserve-archive.tar.gz
    qwen_raw = {}
    qwen_tar = Path(r"D:\ICME\independent-validation-data\qwen-reserve-archive.tar.gz")
    if qwen_tar.exists():
        with tarfile.open(qwen_tar) as tf:
            for m in tf.getmembers():
                if m.name.endswith("/result.svg"):
                    sha = Path(m.name).parent.name
                    if sha in reserve_shas:
                        try:
                            qwen_raw[sha] = extract_svg_directed_edges(tf.extractfile(m).read())
                        except Exception:
                            pass

    # 4 & 5. VTracer and CV-FlowVec raw have 0 directed semantic markers (empty base edges, native viewport)
    empty_raw = {sha: ((0.0, 0.0, float(size_by_sha[sha][0]), float(size_by_sha[sha][1])), []) for sha in size_by_sha}

    table = {}
    eval_specs = [
        ("Unlimited-SVG (Raw)", usvg_raw, {}),
        ("Unlimited-SVG + baseline", usvg_raw, _load_added_from_json(args.repo / "experiments/reserve-independent-ablation.json", "baseline")),
        ("Unlimited-SVG + hybrid", usvg_raw, _load_added_from_json(args.repo / "experiments/reserve-independent-ablation.json", "hybrid")),
        ("Unlimited-SVG + attach", usvg_raw, _load_added_from_json(args.repo / "experiments/reserve-independent-ablation.json", "attach")),
        ("Unlimited-SVG + ours_full", usvg_raw, _load_added_from_json(args.repo / "experiments/reserve-independent-ablation.json", "solid")),
        ("gpt-6.2-sol (Raw)", gpt_raw, {}),
        ("gpt-6.2-sol + ours_full", gpt_raw, _load_added_from_json(args.repo / "experiments/reserve-gpt62sol.json", "ours_full")),
        ("gpt-4o (Raw)", gpt4o_raw, {}),
        ("gpt-4o + ours_full", gpt4o_raw, _load_added_from_json(args.repo / "experiments/reserve-gpt4o.json", "ours_full")),
        ("VFIG-4B (Raw)", vfig4b_raw, {}),
        ("VFIG-4B + ours_full", vfig4b_raw, _load_added_from_json(args.repo / "experiments/reserve-vfig4b.json", "ours_full")),
        ("Qwen2.5-VL-7B (Raw)", qwen_raw, {}),
        ("Qwen2.5-VL-7B + ours_full", qwen_raw, _load_added_from_json(args.repo / "experiments/reserve-qwen25vl.json", "ours_full")),
        ("VTracer (Raw)", empty_raw, {}),
        ("VTracer + ours_full", empty_raw, _load_added_from_json(args.repo / "experiments/reserve-multi-upstream.json", "ours_full", "vtracer")),
        ("CV-FlowVec (Raw)", empty_raw, {}),
        ("CV-FlowVec + ours_full", empty_raw, _load_added_from_json(args.repo / "experiments/reserve-multi-upstream.json", "ours_full", "cv_flowvec")),
    ]

    print(f"{'Method':28s} | {'Valid':5s} | {'Pred':4s} | {'TP':4s} | {'REV':3s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'X-Comp':6s} | {'X-EdgeR':7s}")
    print("-" * 105)
    for name, raw_map, added_map in eval_specs:
        sc = score_full_graph_batch(raw_map, added_map, samples, annos, size_by_sha, crossings_by_sid)
        table[name] = sc
        print(
            f"{name:28s} | {sc['valid_svgs']:2d}/60 | {sc['pred_edges']:4d} | {sc['TP']:4d} | {sc['REV']:3d} | "
            f"{sc['precision']*100:5.1f}% | {sc['recall']*100:5.1f}% | {sc['f1']*100:5.1f}% | "
            f"{sc['complete_crossings']:2d}/{sc['crossings_total']:3d} | {sc['crossing_edge_recall']*100:6.1f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print("\nSaved full-graph benchmark to", args.out)


if __name__ == "__main__":
    main()
