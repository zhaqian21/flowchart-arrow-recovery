"""Opt 1 & 2: Downstream Graph-Topology Fidelity & Per-Renderer/Edge-Type Breakdown (118 diagrams).

Evaluates across Primary-58, Reserve-60, and Combined-118:
  Opt 1 (Downstream Graph Topology Metrics on G_pred vs G_gt):
    - Directed Reachability (Transitive Closure) Precision / Recall / F1
    - Multi-Hop (>=2 hops) Reachability Recall (downstream reasoning chain continuity)
    - Node In/Out-Degree Exact-Match Accuracy
    - Normalized Edge Graph Edit Distance (lower is better)
  Opt 2 (Per-Renderer & Crossing Breakdown):
    - Graphviz, Mermaid, PlantUML, FlowVQA individual Raw -> +ours_full+audit gains
    - Crossing-edge vs Non-crossing-edge recall & Dashed vs Solid recovery counts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from benchmark_direction_audit import load_audited_batch
from evaluate_full_graph import (
    _edge_tip_and_boxes,
    _parse_svg_path_points,
    _point_to_bbox_dist,
    score_full_graph_batch,
)
from evaluate_spatial_gt import native_node_box
from recovery_arrowhead_net import fit_native_transform


def _nearest_gt_node(pt: np.ndarray, nodes_by_id: dict, max_dist: float) -> str | None:
    best_id, best_d = None, max_dist
    for nid, node in nodes_by_id.items():
        box = native_node_box(node)
        if not box:
            continue
        d = _point_to_bbox_dist(pt, box)
        if d <= best_d:
            best_d = d
            best_id = nid
    return best_id


def _graph_topology_for_doc(
    vp,
    raw_edges_svg: list,
    added_list: list[dict],
    anno: dict,
    nsz: tuple[int, int],
    *,
    tip_tol_px: float = 32.0,
    src_tol_px: float = 45.0,
) -> dict:
    """Construct G_gt and G_pred over annotated nodes and compute topology fidelity metrics."""
    nodes = anno.get("nodes", [])
    nodes_by_id = {n["id"]: n for n in nodes}
    gt_edges_anno = anno.get("edges", [])

    G_gt = nx.DiGraph()
    for n in nodes:
        G_gt.add_node(n["id"])
    for e in gt_edges_anno:
        u, v = e.get("source"), e.get("target")
        if u in nodes_by_id and v in nodes_by_id and u != v:
            G_gt.add_edge(u, v)

    x0, y0, vw, vh = vp
    scale = 2.0
    aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
    factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))

    def _svg_to_nat(pt_svg):
        ana = np.array([(pt_svg[0] - x0) * scale, (pt_svg[1] - y0) * scale], dtype=float)
        return (ana - offset) / factor

    pred_nat = [(_svg_to_nat(s), _svg_to_nat(t)) for s, t in raw_edges_svg]
    for a in added_list:
        pts = _parse_svg_path_points(a["d"])
        if len(pts) >= 2:
            pred_nat.append((_svg_to_nat(pts[0]), _svg_to_nat(pts[-1])))

    # Topology uses the original 32/45 px tolerances and projects onto reference
    # nodes. This is a diagnostic separate from the 36/52 px directed-edge score.
    ng, np_ = len(gt_edges_anno), len(pred_nat)
    G_pred = nx.DiGraph()
    for n in nodes:
        G_pred.add_node(n["id"])

    matched_p = set()
    if ng > 0 and np_ > 0:
        BIG = 1e6
        cost = np.full((ng, np_), BIG, dtype=float)
        for i, e in enumerate(gt_edges_anno):
            tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
            if tip_pt is None:
                continue
            for j, (ps, pt) in enumerate(pred_nat):
                dt = float(np.linalg.norm(pt - tip_pt))
                if dt > tip_tol_px:
                    continue
                ds = 1e9
                if src_box:
                    ds = min(ds, _point_to_bbox_dist(ps, src_box))
                if src_pt is not None:
                    ds = min(ds, float(np.linalg.norm(ps - src_pt)))
                if ds <= src_tol_px:
                    cost[i, j] = dt + 0.5 * ds
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] < BIG * 0.5:
                matched_p.add(c)
                u, v = gt_edges_anno[r].get("source"), gt_edges_anno[r].get("target")
                if u in nodes_by_id and v in nodes_by_id and u != v:
                    G_pred.add_edge(u, v)

    # Unmatched predicted edges snap to nearest GT node bboxes (captures false/reversed edges in topology!)
    for j, (ps, pt) in enumerate(pred_nat):
        if j in matched_p:
            continue
        u = _nearest_gt_node(ps, nodes_by_id, src_tol_px)
        v = _nearest_gt_node(pt, nodes_by_id, tip_tol_px)
        if u and v and u != v:
            G_pred.add_edge(u, v)

    # 1. Directed Reachability (Transitive Closure)
    tc_gt = set(nx.transitive_closure(G_gt).edges())
    tc_pr = set(nx.transitive_closure(G_pred).edges())
    reach_tp = len(tc_gt & tc_pr)
    reach_gt = len(tc_gt)
    reach_pr = len(tc_pr)

    # 2. Multi-hop (>= 2 hops) Reachability Recall
    mh_gt = set()
    for u in G_gt.nodes():
        dists = nx.single_source_shortest_path_length(G_gt, u)
        for v, d in dists.items():
            if d >= 2:
                mh_gt.add((u, v))
    mh_tp = len(mh_gt & tc_pr)

    # 3. Node In/Out-Degree Exact-Match
    deg_exact = sum(
        1
        for n in G_gt.nodes()
        if G_pred.in_degree(n) == G_gt.in_degree(n) and G_pred.out_degree(n) == G_gt.out_degree(n)
    )

    # 4. Edge Symmetric Difference (Graph Edit Distance on edges)
    e_gt = set(G_gt.edges())
    e_pr = set(G_pred.edges())
    edge_sym_diff = len(e_gt ^ e_pr)

    return dict(
        n_nodes=len(G_gt.nodes()),
        n_gt_edges=len(e_gt),
        reach_gt=reach_gt,
        reach_pr=reach_pr,
        reach_tp=reach_tp,
        mh_gt=len(mh_gt),
        mh_tp=mh_tp,
        deg_exact=deg_exact,
        edge_sym_diff=edge_sym_diff,
    )


def _agg_topology(rows: list[dict]) -> dict:
    r_gt = sum(r["reach_gt"] for r in rows)
    r_pr = sum(r["reach_pr"] for r in rows)
    r_tp = sum(r["reach_tp"] for r in rows)
    rp = r_tp / max(r_pr, 1)
    rr = r_tp / max(r_gt, 1)
    rf1 = 2 * rp * rr / max(rp + rr, 1e-9)

    mh_gt = sum(r["mh_gt"] for r in rows)
    mh_tp = sum(r["mh_tp"] for r in rows)
    n_nodes = sum(r["n_nodes"] for r in rows)
    deg_exact = sum(r["deg_exact"] for r in rows)
    n_e = sum(r["n_gt_edges"] for r in rows)
    ged = sum(r["edge_sym_diff"] for r in rows)
    return dict(
        reach_gt_pairs=r_gt,
        reach_tp=r_tp,
        reach_precision_pct=round(100.0 * rp, 2),
        reach_recall_pct=round(100.0 * rr, 2),
        reach_f1_pct=round(100.0 * rf1, 2),
        multihop_gt_pairs=mh_gt,
        multihop_tp=mh_tp,
        multihop_recall_pct=round(100.0 * mh_tp / max(mh_gt, 1), 2),
        node_degree_exact_pct=round(100.0 * deg_exact / max(n_nodes, 1), 2),
        norm_edge_ged=round(ged / max(n_e, 1), 4),
    )


def topology_report(pri, res):
    # --- Opt 1: Graph Topology Fidelity ---
    topo_report = {}
    for split_name, packs in [("Primary-58", [pri]), ("Reserve-60", [res]), ("Combined-118", [pri, res])]:
        topo_report[split_name] = {}
        print(f"\n=== Opt 1: Graph Topology Fidelity ({split_name}) ===")
        for mname, edge_key, add_key in [
            ("Unlimited-SVG (Raw)", "raw_edges", None),
            ("Unlimited-SVG + baseline", "raw_edges", "baseline"),
            ("Unlimited-SVG + ours_full", "raw_edges", "solid"),
            ("Unlimited-SVG + ours_full + dir_audit", "audited_edges", "solid"),
        ]:
            rows = []
            for pk in packs:
                rmap = pk[edge_key]
                amap = pk["additions"][add_key] if add_key else {}
                for s in pk["samples"]:
                    sha = s["image_sha256"]
                    if sha not in rmap or sha not in pk["annos"] or sha not in pk["size_by_sha"]:
                        continue
                    vp, edges_svg = rmap[sha]
                    rows.append(_graph_topology_for_doc(vp, edges_svg, amap.get(sha, []), pk["annos"][sha], pk["size_by_sha"][sha]))
            agg = _agg_topology(rows)
            topo_report[split_name][mname] = agg
            print(
                f"  {mname:38s} | Reach P={agg['reach_precision_pct']:5.2f}% R={agg['reach_recall_pct']:5.2f}% "
                f"F1={agg['reach_f1_pct']:5.2f}% (TP={agg['reach_tp']:5d}) | "
                f"2+Hop R={agg['multihop_recall_pct']:5.2f}% | DegAcc={agg['node_degree_exact_pct']:5.2f}% | "
                f"GED={agg['norm_edge_ged']:.4f}"
            )

    # --- Opt 2: Per-Renderer Breakdown ---
    renderer_report = {}
    groups = ["graphviz", "mermaid", "plantuml", "flowvqa"]
    for split_name, packs in [("Primary-58", [pri]), ("Reserve-60", [res]), ("Combined-118", [pri, res])]:
        renderer_report[split_name] = {}
        print(f"\n=== Opt 2: Per-Renderer Breakdown ({split_name}) ===")
        for grp in groups:
            raw_tot = dict(valid=0, gt=0, pred=0, tp=0, rev=0, x_tot=0, x_comp=0, x_ehit=0)
            our_tot = dict(valid=0, gt=0, pred=0, tp=0, rev=0, x_tot=0, x_comp=0, x_ehit=0)
            for pk in packs:
                sub_s = [s for s in pk["samples"] if s.get("group") == grp and s["image_sha256"] in pk["raw_edges"]]
                if not sub_s:
                    continue
                shas = {s["image_sha256"] for s in sub_s}
                sub_raw = {k: v for k, v in pk["raw_edges"].items() if k in shas}
                sub_aud = {k: v for k, v in pk["audited_edges"].items() if k in shas}
                sub_add = {k: v for k, v in pk["additions"]["solid"].items() if k in shas}
                sc_r = score_full_graph_batch(sub_raw, {}, sub_s, pk["annos"], pk["size_by_sha"], pk["crossings_by_sid"])
                sc_o = score_full_graph_batch(sub_aud, sub_add, sub_s, pk["annos"], pk["size_by_sha"], pk["crossings_by_sid"])
                for acc, sc in [(raw_tot, sc_r), (our_tot, sc_o)]:
                    acc["valid"] += sc["valid_svgs"]
                    acc["gt"] += sc["gt_edges"]
                    acc["pred"] += sc["pred_edges"]
                    acc["tp"] += sc["TP"]
                    acc["rev"] += sc["REV"]
                    acc["x_tot"] += sc["crossings_total"]
                    acc["x_comp"] += sc["complete_crossings"]
                    acc["x_ehit"] += round(sc["crossing_edge_recall"] * 2 * sc["crossings_total"])

            def _fmt(a):
                p = a["tp"] / max(a["pred"], 1)
                r = a["tp"] / max(a["gt"], 1)
                f1 = 2 * p * r / max(p + r, 1e-9)
                xr = a["x_ehit"] / max(2 * a["x_tot"], 1)
                return dict(valid=a["valid"], gt_edges=a["gt"], TP=a["tp"], REV=a["rev"],
                            precision_pct=round(100*p, 2), recall_pct=round(100*r, 2), f1_pct=round(100*f1, 2),
                            x_comp=a["x_comp"], x_tot=a["x_tot"], x_edge_recall_pct=round(100*xr, 2))

            rf, of = _fmt(raw_tot), _fmt(our_tot)
            renderer_report[split_name][grp] = dict(raw=rf, ours=of, delta_TP=of["TP"] - rf["TP"],
                                                    delta_REV=of["REV"] - rf["REV"],
                                                    delta_F1_pp=round(of["f1_pct"] - rf["f1_pct"], 2),
                                                    delta_x_comp=of["x_comp"] - rf["x_comp"])
            print(
                f"  {grp:10s} (n={rf['valid']:2d}, GT={rf['gt_edges']:4d}) | "
                f"TP: {rf['TP']:3d}->{of['TP']:3d} ({of['TP']-rf['TP']:+3d}) | "
                f"REV: {rf['REV']:2d}->{of['REV']:2d} ({of['REV']-rf['REV']:+3d}) | "
                f"F1: {rf['f1_pct']:5.1f}%->{of['f1_pct']:5.1f}% ({of['f1_pct']-rf['f1_pct']:+.2f}pp) | "
                f"X-Comp: {rf['x_comp']:2d}->{of['x_comp']:2d}/{rf['x_tot']:2d}"
            )

    return dict(topology_fidelity=topo_report, per_renderer_breakdown=renderer_report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "topology-and-breakdown.json")
    args = p.parse_args()

    pri = load_audited_batch("primary", args.repo, args.cache, args.workers)
    res = load_audited_batch("reserve", args.repo, args.cache, args.workers)
    payload = topology_report(pri, res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nSaved Opt 1 & 2 report to", args.out)


if __name__ == "__main__":
    main()
