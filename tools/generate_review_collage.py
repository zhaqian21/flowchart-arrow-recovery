"""Generate side-by-side visual human-review collage for all 45 Reserve-60 additions.

Renders paired crops (Original PNG | Recovered Arrow Overlay with tail/tip & GT verdict)
into multi-page PNG collages and exports a review spreadsheet CSV so every recovered
edge on the frozen independent test set can be audited visually.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_spatial_gt import (
    _edge_tip_and_boxes,
    _parse_svg_path_points,
    _point_to_bbox_dist,
    _svg_viewport,
    reference_edge_id,
)
from recovery_arrowhead_net import fit_native_transform, load_native_rgb


def _render_card(
    native_rgb: np.ndarray,
    nat_pts: np.ndarray,
    header_text: str,
    verdict: str,
    card_w: int = 560,
    crop_h: int = 220,
    header_h: int = 34,
) -> Image.Image:
    h_img, w_img = native_rgb.shape[:2]
    xs, ys = nat_pts[:, 0], nat_pts[:, 1]
    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
    pad = max(48.0, 0.28 * max(x1 - x0, y1 - y0))
    cx0 = max(0, int(math.floor(x0 - pad)))
    cy0 = max(0, int(math.floor(y0 - pad)))
    cx1 = min(w_img, int(math.ceil(x1 + pad)))
    cy1 = min(h_img, int(math.ceil(y1 + pad)))

    crop_orig = native_rgb[cy0:cy1, cx0:cx1].copy()
    crop_over = crop_orig.copy()

    local_pts = nat_pts - np.array([cx0, cy0], dtype=np.float64)
    # Color code by spatial GT verdict: TP = teal/green, REV = amber, FP = crimson
    if verdict == "TP":
        line_col = (0, 175, 110)
        badge_col = (22, 163, 74)
    elif verdict == "REV":
        line_col = (217, 119, 6)
        badge_col = (217, 119, 6)
    else:
        line_col = (220, 38, 38)
        badge_col = (220, 38, 38)

    pts_i = np.rint(local_pts).astype(np.int32).reshape(-1, 1, 2)
    thickness = max(2, int(round(max(crop_orig.shape[:2]) / 95.0)))
    cv2.polylines(crop_over, [pts_i], False, line_col, thickness, cv2.LINE_AA)
    # Tail = blue circle, Tip = red/magenta filled circle + white ring
    p_tail = tuple(np.rint(local_pts[0]).astype(int))
    p_tip = tuple(np.rint(local_pts[-1]).astype(int))
    rad = max(4, thickness + 2)
    cv2.circle(crop_over, p_tail, rad, (37, 99, 235), -1, cv2.LINE_AA)
    cv2.circle(crop_over, p_tip, rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(crop_over, p_tip, rad, (220, 38, 38), -1, cv2.LINE_AA)

    half_w = (card_w - 6) // 2

    def _fit_panel(arr: np.ndarray) -> Image.Image:
        pil = Image.fromarray(arr)
        pw, ph = pil.size
        s = min(half_w / max(pw, 1), crop_h / max(ph, 1))
        nw, nh = max(1, int(round(pw * s))), max(1, int(round(ph * s)))
        resized = pil.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (half_w, crop_h), (248, 250, 252))
        canvas.paste(resized, ((half_w - nw) // 2, (crop_h - nh) // 2))
        return canvas

    card = Image.new("RGB", (card_w, header_h + crop_h + 2), (255, 255, 255))
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, card_w, header_h], fill=(30, 41, 59))
    draw.rectangle([0, 0, 56, header_h], fill=badge_col)
    font = ImageFont.load_default()
    draw.text((12, 10), verdict, fill=(255, 255, 255), font=font)
    draw.text((64, 10), header_text[:72], fill=(241, 245, 249), font=font)

    left = _fit_panel(crop_orig)
    right = _fit_panel(crop_over)
    card.paste(left, (2, header_h + 1))
    card.paste(right, (half_w + 4, header_h + 1))
    draw.line([(half_w + 2, header_h), (half_w + 2, header_h + crop_h + 1)], fill=(203, 213, 225), width=2)
    draw.rectangle([0, 0, card_w - 1, header_h + crop_h + 1], outline=(148, 163, 184), width=1)
    return card


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--fig-dir", type=Path, default=Path(r"D:\ICME\figures"))
    p.add_argument("--csv-out", type=Path, default=TOOLS.parent / "experiments" / "reserve-45-review-sheet.csv")
    p.add_argument("--tip-tol", type=float, default=32.0)
    p.add_argument("--src-tol", type=float, default=45.0)
    args = p.parse_args()

    ablation_path = args.repo / "experiments/reserve-independent-ablation.json"
    data = json.loads(ablation_path.read_text(encoding="utf-8"))

    # Load frozen PNG paths & sizes
    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                png_by_sha[h] = fp
                with Image.open(fp) as im:
                    size_by_sha[h] = im.size

    # Load Reserve annotations
    annos = {}
    for root, _, fs in os.walk(args.repo / "experiments/reserve-annotations"):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    # Load SVG viewports from reserve-60.tar.gz
    vp_by_sha = {}
    with tarfile.open(args.repo / "experiments/paired-validation/reserve-60.tar.gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha and svg_name in members and st.get("final_svg_valid"):
                vp_by_sha[sha] = _svg_viewport(tf.extractfile(members[svg_name]).read())

    rows = [r for r in data["results"] if r["config"] == "solid" and r.get("added")]
    cards = []
    csv_rows = []
    idx = 0
    rgb_cache = {}

    for r in rows:
        sha = r["sha"]
        anno = annos.get(sha)
        vp = vp_by_sha.get(sha)
        nsz = size_by_sha.get(sha)
        if not anno or not vp or not nsz or sha not in png_by_sha:
            continue
        if sha not in rgb_cache:
            rgb_cache[sha] = load_native_rgb(png_by_sha[sha])
        native_rgb = rgb_cache[sha]

        x0, y0, vw, vh = vp
        scale = 2.0
        aw, ah = max(1, round(vw * scale)), max(1, round(vh * scale))
        factor, offset = fit_native_transform(nsz, (aw, ah), (0.0, 0.0))
        nodes_by_id = {n["id"]: n for n in anno.get("nodes", [])}

        for a in r["added"]:
            svg_pts = _parse_svg_path_points(a["d"])
            if len(svg_pts) < 2:
                continue
            idx += 1
            ana_pts = np.column_stack([(svg_pts[:, 0] - x0) * scale, (svg_pts[:, 1] - y0) * scale])
            nat_pts = (ana_pts - offset) / factor
            p_src, p_tgt = nat_pts[0], nat_pts[-1]

            best_match, best_rev = None, None
            for e in anno.get("edges", []):
                tip_pt, src_pt, src_box, _ = _edge_tip_and_boxes(e, nodes_by_id)
                if tip_pt is None:
                    continue
                d_tip_fwd = float(np.linalg.norm(p_tgt - tip_pt))
                d_tip_rev = float(np.linalg.norm(p_src - tip_pt))
                d_src_fwd = 1e9
                if src_box:
                    d_src_fwd = min(d_src_fwd, _point_to_bbox_dist(p_src, src_box))
                if src_pt is not None:
                    d_src_fwd = min(d_src_fwd, float(np.linalg.norm(p_src - src_pt)))
                if d_tip_fwd <= args.tip_tol and d_src_fwd <= args.src_tol:
                    sc = d_tip_fwd + 0.5 * d_src_fwd
                    if best_match is None or sc < best_match[0]:
                        best_match = (sc, e)
                elif d_tip_rev <= args.tip_tol:
                    d_src_rev = 1e9
                    if src_box:
                        d_src_rev = min(d_src_rev, _point_to_bbox_dist(p_tgt, src_box))
                    if src_pt is not None:
                        d_src_rev = min(d_src_rev, float(np.linalg.norm(p_tgt - src_pt)))
                    if d_src_rev <= args.src_tol:
                        best_rev = e

            if best_match is not None:
                verdict = "TP"
                matched_id = reference_edge_id(best_match[1])
            elif best_rev is not None:
                verdict = "REV"
                matched_id = reference_edge_id(best_rev)
            else:
                verdict = "FP"
                matched_id = ""

            style = "solid" if a.get("is_solid") else "dashed"
            ev = a.get("evidence", {})
            ori_src = a.get("orientation_source", ev.get("orientation_source", "learned"))
            score = a.get("score", ev.get("score", 0.0))
            short_sid = Path(r["sample_id"]).name if "/" in r["sample_id"] else r["sample_id"]
            header = f"#{idx:02d} | {r['group']} | {style} | s={float(score):.2f} | {short_sid}"
            cards.append(_render_card(native_rgb, nat_pts, header, verdict))
            csv_rows.append(dict(
                idx=idx,
                sample_id=r["sample_id"],
                group=r["group"],
                style=style,
                orientation_source=ori_src,
                score=round(float(score), 4),
                spatial_gt_verdict=verdict,
                matched_gt_edge=matched_id,
                human_verdict="",
                notes="",
            ))

    # Write CSV checklist
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Pack cards into 3x5 grid pages (15 cards per page -> 3 pages for 45 cards)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    cols, per_page = 3, 15
    gap = 12
    cw, ch = cards[0].size
    pages = []
    for p_idx in range(0, len(cards), per_page):
        chunk = cards[p_idx : p_idx + per_page]
        n_rows = math.ceil(len(chunk) / cols)
        sheet_w = cols * cw + (cols + 1) * gap
        sheet_h = n_rows * ch + (n_rows + 1) * gap
        sheet = Image.new("RGB", (sheet_w, sheet_h), (241, 245, 249))
        for k, card in enumerate(chunk):
            rr, cc = divmod(k, cols)
            sheet.paste(card, (gap + cc * (cw + gap), gap + rr * (ch + gap)))
        out_png = args.fig_dir / f"reserve_review_collage_p{p_idx // per_page + 1}.png"
        sheet.save(out_png)
        pages.append(out_png)

    verdicts = {v: sum(1 for r in csv_rows if r["spatial_gt_verdict"] == v) for v in ("TP", "REV", "FP")}
    print(f"Generated {len(cards)} review cards across {len(pages)} pages: {verdicts}")
    for pg in pages:
        print("  Page:", pg)
    print("  CSV :", args.csv_out)


if __name__ == "__main__":
    main()
