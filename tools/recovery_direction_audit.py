"""Corrective direction auditing for existing predicted SVG arrows using ArrowheadNet.

Audits every existing directed arrow (<path>/<line>/<polyline> with marker-end/start)
in the upstream SVG against the original native-resolution PNG. When ArrowheadNet
strongly confirms the arrowhead is at the opposite end (p_opp >= 0.85 and
p_marked <= 0.20), reverses the SVG path geometry cleanly while preserving curves.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import svgelements as se

from recovery_arrowhead_net import (
    analysis_to_native_transform,
    extract_endpoint_patch,
    load_arrowhead_net,
)
from recovery_inputs import _sample, _shape_path, _tag


def _outward_unit(pts: np.ndarray, span: float) -> np.ndarray:
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()
    idx = min(1 + int(np.searchsorted(d, span)), len(pts) - 1)
    delta = pts[0] - pts[idx]
    return delta / max(float(np.linalg.norm(delta)), 1e-8)


def _reverse_svg_element(el: ET.Element) -> bool:
    """Reverse the geometric direction of an SVG <path>, <line>, or <polyline> in-place."""
    name = _tag(el)
    if name == "line":
        x1, y1 = el.get("x1", "0"), el.get("y1", "0")
        x2, y2 = el.get("x2", "0"), el.get("y2", "0")
        el.set("x1", x2)
        el.set("y1", y2)
        el.set("x2", x1)
        el.set("y2", y1)
        return True
    if name == "polyline":
        nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", el.get("points", ""))
        if len(nums) >= 4:
            pairs = [(nums[i], nums[i + 1]) for i in range(0, (len(nums) // 2) * 2, 2)]
            pairs.reverse()
            el.set("points", " ".join(f"{x},{y}" for x, y in pairs))
            return True
        return False
    if name == "path":
        path = _shape_path(el)
        if not path:
            return False
        try:
            path.reverse()
            el.set("d", path.d())
            return True
        except Exception:
            return False
    return False


def _estimate_shaft_color(native_rgb: np.ndarray, pts_analysis: np.ndarray, factor: np.ndarray, offset: np.ndarray):
    nh, nw = native_rgb.shape[:2]
    idx = np.linspace(0, len(pts_analysis) - 1, min(len(pts_analysis), 24)).astype(int)
    nat = np.rint((pts_analysis[idx] - offset) / factor).astype(int)
    cols = []
    for x, y in nat:
        if 0 <= x < nw and 0 <= y < nh:
            c = native_rgb[y, x]
            if int(c.min()) < 225:
                cols.append(c)
    if not cols:
        return None
    return tuple(float(v) for v in np.median(cols, axis=0))


def _shaft_ink_support(ink: np.ndarray, pts: np.ndarray, radius: int = 3) -> float:
    h, w = ink.shape
    idx = np.linspace(0, len(pts) - 1, min(len(pts), 24)).astype(int)
    hits = 0
    for x, y in np.rint(pts[idx]).astype(int):
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        if x0 < x1 and y0 < y1 and ink[y0:y1, x0:x1].any():
            hits += 1
    return hits / max(len(idx), 1)


def audit_and_flip_directions(
    root: ET.Element,
    inputs,
    native_rgb: np.ndarray,
    *,
    flip_hi: float = 0.92,
    flip_lo: float = 0.08,
    min_margin: float = 0.80,
) -> list[dict]:
    """Audit existing directed arrows in `root` and flip strongly-confirmed reversals in-place."""
    if native_rgb is None:
        return []
    factor, offset = analysis_to_native_transform(native_rgb.shape[:2], inputs)
    area_scale = float(np.sqrt(np.prod(factor)))
    net = load_arrowhead_net()
    markers = {el.get("id") for el in root.iter() if _tag(el) == "marker" and el.get("id")}

    def has_marker(props: dict[str, str], key: str) -> bool:
        val = props.get(key, props.get("marker", ""))
        m = re.fullmatch(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""", val.strip())
        return m is not None and m[1] in markers

    flips: list[dict] = []
    scale = inputs.scale
    ox, oy = inputs.origin

    def visit(el: ET.Element, matrix: se.Matrix, style: dict[str, str]):
        name = _tag(el)
        if name in {"defs", "marker", "clipPath", "mask", "symbol"}:
            return
        inherited = dict(style)
        inherited.update(el.attrib)
        for decl in el.get("style", "").split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                inherited[k.strip()] = v.strip()
        if inherited.get("display") == "none" or inherited.get("visibility") == "hidden":
            return
        if "transform" in el.attrib:
            try:
                matrix = se.Matrix(el.attrib["transform"]) @ matrix
            except Exception:
                pass

        if name in {"path", "line", "polyline"}:
            start = has_marker(inherited, "marker-start")
            end = has_marker(inherited, "marker-end")
            # Only audit unidirectional arrows (never flip bidirectional arrows!)
            if start ^ end:
                path = _shape_path(el)
                if path and not isinstance(path[-1], se.Close):
                    pts = _sample(path, matrix)
                    if pts is not None and len(pts) >= 2:
                        # Orient `oriented` from current source -> current marked target
                        oriented = pts if end else pts[::-1]
                        total_len = float(np.linalg.norm(np.diff(oriented, axis=0), axis=1).sum())
                        if total_len >= max(20.0 * scale, 32.0) and (
                            not inputs.ink.any() or _shaft_ink_support(inputs.ink, oriented, radius=max(2, round(1.5 * scale))) >= 0.50
                        ):
                            # Use stable native stroke width (avoids blowing up window on ultra-wide diagrams)
                            w_nat = 2.0
                            span = max(8.0 * scale, 12.0)
                            r_color = _estimate_shaft_color(native_rgb, oriented, factor, offset)

                            tgt_dir = _outward_unit(oriented[::-1], span)
                            opp_dir = _outward_unit(oriented, span)
                            d_tgt = tgt_dir / factor
                            d_tgt /= max(float(np.linalg.norm(d_tgt)), 1e-8)
                            d_opp = opp_dir / factor
                            d_opp /= max(float(np.linalg.norm(d_opp)), 1e-8)

                            # Gate 2: multi-offset consistency (both 3w and 6w native backoffs must agree!)
                            marked_scores, opp_scores, opp_revs = [], [], []
                            for bo_w in (3.0, 6.0):
                                bo_nat = bo_w * w_nat
                                q_tgt = (oriented[-1] - offset) / factor - bo_nat * d_tgt
                                q_opp = (oriented[0] - offset) / factor - bo_nat * d_opp
                                pm, _ = net.predict(
                                    extract_endpoint_patch(native_rgb, q_tgt, d_tgt, w_nat, route_color=r_color)
                                )
                                po, _ = net.predict(
                                    extract_endpoint_patch(native_rgb, q_opp, d_opp, w_nat, route_color=r_color)
                                )
                                marked_scores.append(float(pm[1]))
                                opp_scores.append(float(po[1]))
                                opp_revs.append(float(po[2]))

                            p_marked = max(marked_scores)
                            p_opp = min(opp_scores)
                            if (p_opp >= flip_hi and p_marked <= flip_lo and
                                    (p_opp - p_marked) >= min_margin and max(opp_revs) <= 0.15):
                                if _reverse_svg_element(el):
                                    el.set("data-direction-flipped", "true")
                                    flips.append(dict(
                                        tag=name,
                                        old_source_svg=list(inputs.to_svg(oriented[0])),
                                        old_target_svg=list(inputs.to_svg(oriented[-1])),
                                        p_marked=round(p_marked, 4),
                                        p_opposite=round(p_opp, 4),
                                    ))

        for child in el:
            visit(child, matrix, inherited)

    visit(root, se.Matrix(scale, 0, 0, scale, -ox * scale, -oy * scale), {})
    return flips
