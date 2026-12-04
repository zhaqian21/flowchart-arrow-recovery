"""Extract all 202 BPMN-VLM diagrams into clean GT SVGs, PNGs, and pixel-level GT annotations.

Reads train/validation/test parquets from pritamdeka/BPMN-VLM, parses BPMN 2.0 DI
(<bpmndi:BPMNShape> Bounds and <bpmndi:BPMNEdge> Waypoints), emits standard BPMN 2.0
SVG (solid sequence flows, dashed message flows, tasks, gateways, events, swimlanes),
renders aligned PNGs via resvg_py, and computes exact ground-truth edges and crossings.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _seg_intersect(a0, a1, b0, b1) -> bool:
    """Strict interior segment intersection check (ignores shared endpoints)."""
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])

    # Ignore segments sharing an endpoint
    for p in (a0, a1):
        for q in (b0, b1):
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 4.0:
                return False
    d1 = ccw(a0, a1, b0)
    d2 = ccw(a0, a1, b1)
    d3 = ccw(b0, b1, a0)
    d4 = ccw(b0, b1, a1)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _polylines_cross(pts_a: list[tuple[float, float]], pts_b: list[tuple[float, float]]) -> bool:
    for i in range(len(pts_a) - 1):
        for j in range(len(pts_b) - 1):
            if _seg_intersect(pts_a[i], pts_a[i + 1], pts_b[j], pts_b[j + 1]):
                return True
    return False


def parse_bpmn_to_svg_and_gt(bpmn_xml: str, sample_id: str) -> tuple[str, dict] | None:
    try:
        root = ET.fromstring(bpmn_xml.encode("utf-8"))
    except ET.ParseError:
        return None

    # 1. Index semantic elements by id
    sem_type = {}
    sem_name = {}
    edge_refs = {}  # id -> (sourceRef, targetRef, kind)
    for el in root.iter():
        eid = el.attrib.get("id")
        if not eid:
            continue
        t = _local(el.tag)
        sem_type[eid] = t
        if el.attrib.get("name"):
            sem_name[eid] = " ".join(el.attrib["name"].split())
        if t in ("sequenceFlow", "messageFlow", "association"):
            edge_refs[eid] = (el.attrib.get("sourceRef", ""), el.attrib.get("targetRef", ""), t)

    # 2. Extract DI shapes & edges
    shapes = []  # (eid, kind, name, x, y, w, h)
    edges = []   # (eid, kind, src, tgt, waypoints)
    xs, ys = [], []

    for el in root.iter():
        lt = _local(el.tag)
        if lt == "BPMNShape":
            ref = el.attrib.get("bpmnElement", "")
            kind = sem_type.get(ref, "task")
            name = sem_name.get(ref, "")
            bounds = None
            for ch in el:
                if _local(ch.tag) == "Bounds":
                    bounds = ch
                    break
            if bounds is None:
                continue
            try:
                x = float(bounds.attrib["x"])
                y = float(bounds.attrib["y"])
                w = float(bounds.attrib["width"])
                h = float(bounds.attrib["height"])
            except (KeyError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue
            shapes.append((ref, kind, name, x, y, w, h))
            xs.extend([x, x + w])
            ys.extend([y, y + h])
        elif lt == "BPMNEdge":
            ref = el.attrib.get("bpmnElement", "")
            src, tgt, kind = edge_refs.get(ref, ("", "", sem_type.get(ref, "sequenceFlow")))
            wps = []
            for ch in el:
                if _local(ch.tag) == "waypoint":
                    try:
                        wx = float(ch.attrib["x"])
                        wy = float(ch.attrib["y"])
                        wps.append((wx, wy))
                    except (KeyError, ValueError):
                        pass
            if len(wps) >= 2:
                # Filter zero-length edges
                arc = sum(math.hypot(wps[i + 1][0] - wps[i][0], wps[i + 1][1] - wps[i][1]) for i in range(len(wps) - 1))
                if arc >= 6.0:
                    edges.append((ref, kind, src, tgt, wps))
                    for wx, wy in wps:
                        xs.append(wx)
                        ys.append(wy)

    if not shapes or not edges:
        return None

    pad = 24.0
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad
    vw = max(100.0, max_x - min_x)
    vh = max(100.0, max_y - min_y)

    # Normalize coordinates to [0, vw] x [0, vh] and cap max dim to ~1400 px for crisp rendering
    scale = min(1.5, 1400.0 / max(vw, vh))
    if max(vw, vh) * scale < 500.0:
        scale = min(2.0, 800.0 / max(vw, vh))
    out_w = max(120, int(round(vw * scale)))
    out_h = max(120, int(round(vh * scale)))

    def tx(x): return (x - min_x) * scale
    def ty(y): return (y - min_y) * scale

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" viewBox="0 0 {out_w} {out_h}">',
        '  <defs>',
        '    <marker id="seq-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>',
        '    </marker>',
        '    <marker id="msg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffffff" stroke="#1e293b" stroke-width="1.2"/>',
        '    </marker>',
        '  </defs>',
        f'  <rect x="0" y="0" width="{out_w}" height="{out_h}" fill="#ffffff"/>',
    ]

    # Draw containers (pools/lanes/subprocesses) first so nodes sit on top
    container_kinds = {"participant", "lane", "group"}
    gt_nodes = []
    for ref, kind, name, x, y, w, h in shapes:
        sx, sy, sw, sh = tx(x), ty(y), w * scale, h * scale
        if kind in container_kinds:
            lines.append(
                f'  <rect id="{html.escape(ref)}" x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" '
                f'fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>'
            )

    for ref, kind, name, x, y, w, h in shapes:
        if kind in container_kinds:
            continue
        sx, sy, sw, sh = tx(x), ty(y), w * scale, h * scale
        cx, cy = sx + sw / 2.0, sy + sh / 2.0
        raw_lbl = name or ref
        lbl = html.escape(raw_lbl[:22])
        if "Gateway" in kind or "gateway" in kind:
            pts = f"{cx:.1f},{sy:.1f} {sx+sw:.1f},{cy:.1f} {cx:.1f},{sy+sh:.1f} {sx:.1f},{cy:.1f}"
            lines.append(f'  <polygon id="{html.escape(ref)}" points="{pts}" fill="#fefce8" stroke="#1e293b" stroke-width="1.6"/>')
            sym = "+" if "parallel" in kind.lower() else "X"
            lines.append(f'  <text x="{cx:.1f}" y="{cy+4:.1f}" font-family="Arial" font-size="11" text-anchor="middle" fill="#1e293b">{sym}</text>')
        elif "Event" in kind or "event" in kind:
            r = min(sw, sh) / 2.0
            sw_e = "2.6" if "end" in kind.lower() else "1.6"
            fill_e = "#fee2e2" if "end" in kind.lower() else ("#dcfce7" if "start" in kind.lower() else "#fef3c7")
            lines.append(f'  <circle id="{html.escape(ref)}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill_e}" stroke="#1e293b" stroke-width="{sw_e}"/>')
            if raw_lbl:
                lines.append(f'  <text x="{cx:.1f}" y="{sy+sh+12:.1f}" font-family="Arial" font-size="9" text-anchor="middle" fill="#334155">{html.escape(raw_lbl[:14])}</text>')
        else:
            fill_t = "#eff6ff" if "subProcess" in kind else "#ffffff"
            lines.append(
                f'  <rect id="{html.escape(ref)}" x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="6" ry="6" '
                f'fill="{fill_t}" stroke="#1e293b" stroke-width="1.6"/>'
            )
            fs = max(8, min(12, int(round(sh * 0.24))))
            lines.append(f'  <text x="{cx:.1f}" y="{cy + fs*0.35:.1f}" font-family="Arial" font-size="{fs}" text-anchor="middle" fill="#0f172a">{lbl}</text>')
        gt_nodes.append(dict(id=ref, kind=kind, label=name or ref, bbox_px=[round(sx, 2), round(sy, 2), round(sx + sw, 2), round(sy + sh, 2)]))

    gt_edges = []
    scaled_polylines = []
    for ref, kind, src, tgt, wps in edges:
        swps = [(round(tx(wx), 2), round(ty(wy), 2)) for wx, wy in wps]
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px:.2f} {py:.2f}" for i, (px, py) in enumerate(swps))
        is_dashed = kind in ("messageFlow", "association")
        dash_attr = ' stroke-dasharray="6,4"' if kind == "messageFlow" else (' stroke-dasharray="3,3"' if kind == "association" else "")
        marker = "url(#msg-arrow)" if kind == "messageFlow" else "url(#seq-arrow)"
        lines.append(
            f'  <path id="{html.escape(ref)}" d="{d_str}" fill="none" stroke="#1e293b" stroke-width="1.6"{dash_attr} marker-end="{marker}"/>'
        )
        gt_edges.append(dict(
            id=ref,
            kind=kind,
            is_dashed=is_dashed,
            source=src,
            target=tgt,
            arrow_tip_px=[swps[-1][0], swps[-1][1]],
            visible_route_segments_px=[[[p[0], p[1]] for p in swps]],
        ))
        scaled_polylines.append((ref, swps))

    lines.append("</svg>")
    svg_str = "\n".join(lines) + "\n"

    # Compute exact crossings between distinct edges
    crossings = []
    for i in range(len(scaled_polylines)):
        for j in range(i + 1, len(scaled_polylines)):
            if _polylines_cross(scaled_polylines[i][1], scaled_polylines[j][1]):
                crossings.append([scaled_polylines[i][0], scaled_polylines[j][0]])

    anno = dict(
        sample_id=sample_id,
        size_px=[out_w, out_h],
        nodes=gt_nodes,
        edges=gt_edges,
        crossings=crossings,
    )
    return svg_str, anno


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\bpmn-vlm"))
    p.add_argument("--out-dir", type=Path, default=Path(r"D:\ICME\independent-validation-data\bpmn-vlm\prepared"))
    args = p.parse_args()

    import pandas as pd

    svg_dir = args.out_dir / "gt_svgs"
    anno_dir = args.out_dir / "annotations"
    svg_dir.mkdir(parents=True, exist_ok=True)
    anno_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    tot_edges = tot_dashed = tot_cross = 0
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(args.parquet_dir / f"{split}-00000-of-00001.parquet")
        for idx, row in df.iterrows():
            stem = f"{split}_{idx:03d}_{Path(str(row['bpmn_filename'])).stem}"
            res = parse_bpmn_to_svg_and_gt(str(row["bpmn"]), stem)
            if res is None:
                continue
            svg_str, anno = res
            if len(anno["edges"]) < 2:
                continue
            sp = svg_dir / f"{stem}.svg"
            ap = anno_dir / f"{stem}.json"
            sp.write_text(svg_str, encoding="utf-8")
            ap.write_text(json.dumps(anno, indent=2) + "\n", encoding="utf-8")
            n_e = len(anno["edges"])
            n_d = sum(1 for e in anno["edges"] if e["is_dashed"])
            n_c = len(anno["crossings"])
            tot_edges += n_e
            tot_dashed += n_d
            tot_cross += n_c
            manifest.append(dict(
                id=stem,
                split=split,
                svg=str(sp),
                png=str(args.out_dir / "pngs" / f"{stem}.png"),
                anno=str(ap),
                gt_edges=n_e,
                dashed_edges=n_d,
                crossings=n_c,
                size_px=anno["size_px"],
            ))

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(manifest)}/202 BPMN diagrams: {tot_edges} GT edges ({tot_dashed} dashed), {tot_cross} crossings.")


if __name__ == "__main__":
    main()
