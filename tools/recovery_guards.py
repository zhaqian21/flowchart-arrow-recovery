"""Check original-image node evidence and associate existing arrow ports."""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from recovery_inputs import _ink
from recovery_native import fit_transform
from recovery_endpoints import _closest_boundary, _outward


def verify_nodes(png, inputs):
    """Use a sizeable enclosing source contour as evidence for a proposed node."""
    with Image.open(png) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    h, w = inputs.ink.shape
    factor, offset = fit_transform(white.size, (w, h), inputs.registration_shift_px)
    native_scale = inputs.scale / math.sqrt(float(np.prod(factor)))
    kept, evidence = [], []
    for node in inputs.nodes:
        box = np.asarray(node.bbox).reshape(2, 2)
        native = (box - offset) / factor
        size = native[1] - native[0]
        margin = np.maximum(3, size * .5)
        lower = np.maximum(0, np.floor(native[0] - margin)).astype(int)
        upper = np.minimum(white.size, np.ceil(native[1] + margin)).astype(int)
        support = 0.
        if np.all(upper > lower):
            rgb = np.asarray(white.crop(tuple(np.r_[lower, upper])))
            raw_ink = _ink(rgb, native_scale).astype("uint8")
            ink = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
            contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            center = (native.mean(axis=0) - lower).astype("float32")
            for index, contour in enumerate(contours):
                x, y, width, height = cv2.boundingRect(contour)
                if x == 0 or y == 0 or x + width >= ink.shape[1] or y + height >= ink.shape[0]:
                    continue
                if not (.6 * size[0] <= width <= 2 * size[0] and .5 * size[1] <= height <= 2.5 * size[1]):
                    continue
                if cv2.contourArea(contour) < .25 * float(np.prod(size)):
                    continue
                if cv2.pointPolygonTest(contour, tuple(map(float, center)), False) < 0:
                    continue
                if hierarchy[0, index, 3] < 0:
                    # A word can become one outer contour after closing.
                    # A true hollow frame encloses a sizeable hole. A solid
                    # dark node instead has strong ink support before closing.
                    filled = np.zeros((height, width), dtype="uint8")
                    cv2.fillPoly(filled, [contour - [x, y]], 1)
                    occupied = raw_ink[y:y+height, x:x+width][filled.astype(bool)]
                    if not len(occupied) or occupied.mean() < .85:
                        continue
                lo = np.maximum(native[0], lower + [x, y])
                hi = np.minimum(native[1], lower + [x + width, y + height])
                overlap = float(np.prod(np.maximum(0, hi - lo)))
                union = float(np.prod(size) + width * height - overlap)
                support = max(support, overlap / max(1, union))
        accepted = support >= .4
        evidence.append(dict(label=node.label, bbox=list(node.bbox), contour_overlap=round(support, 4),
                             accepted=accepted))
        if accepted:
            kept.append(node)
    inputs.nodes = kept
    mask = inputs.text_mask.astype("uint8").copy()
    for node in kept:
        cv2.fillPoly(mask, [np.rint(node.contour).astype("int32")], 1)
    inputs.node_mask = mask.astype(bool)
    return evidence


def match_port(points, nodes, scale, width):
    """Assign a shaft end to a unique node using tangent and node-scale reach."""
    points = np.asarray(points, dtype=float)
    direction = _outward(points, max(3 * scale, 4 * width))
    options = []
    for index, node in enumerate(nodes):
        x0, y0, x1, y1 = node.bbox
        reach = max(6 * scale, .5 * math.sqrt((x1 - x0) * (y1 - y0)))
        hit = _closest_boundary(node, points[0], direction, reach)
        if hit is not None:
            options.append((hit[0] / reach, index))
    options.sort()
    if not options or (len(options) > 1 and options[1][0] - options[0][0] < .2):
        return None
    return options[0][1]


def _outside_nodes(points, nodes):
    return np.asarray([p for p in points
                       if not any(cv2.pointPolygonTest(n.contour, tuple(map(float, p)), False) > 0
                                  for n in nodes)], dtype=float).reshape(-1, 2)


def duplicate_by_ports(arrow, route, inputs, shafts, sample):
    """Match node identities and geometry while preserving raster-supported parallel edges."""
    nodes = inputs.nodes
    proposed = np.asarray(arrow.points, dtype=float)
    pair = [match_port(p, nodes, inputs.scale, route.stroke_width)
            for p in (proposed, proposed[::-1])]
    if None in pair or pair[0] == pair[1]:
        return False
    ports = [nodes[i] for i in pair]
    sizes = [math.sqrt((n.bbox[2] - n.bbox[0]) * (n.bbox[3] - n.bbox[1])) for n in ports]
    tolerance = max(4 * inputs.scale, 3 * route.stroke_width, .25 * min(sizes))
    proposed = _outside_nodes(sample(proposed), ports)
    if len(proposed) < 2:
        return False
    for shaft in shafts:
        shaft = np.asarray(shaft, dtype=float)
        if len(shaft) < 2:
            continue
        other_pair = [match_port(p, nodes, inputs.scale, route.stroke_width)
                      for p in (shaft, shaft[::-1])]
        if other_pair != pair:
            continue
        other = _outside_nodes(sample(shaft), ports)
        if len(other) < 2:
            continue
        distances = np.linalg.norm(proposed[:, None] - other[None, :], axis=2)
        if max(np.median(distances.min(axis=0)), np.median(distances.min(axis=1))) > tolerance:
            continue
        distinct = other[distances.min(axis=0) > 3 * route.stroke_width]
        if len(distinct) >= len(other) / 2:
            radius = max(1, round(route.stroke_width))
            support = []
            for x, y in np.rint(distinct).astype(int):
                ys, xs = slice(max(0, y - radius), y + radius + 1), slice(max(0, x - radius), x + radius + 1)
                support.append((inputs.ink[ys, xs] & ~inputs.node_mask[ys, xs]).any())
            if np.mean(support) >= .5:
                continue
        return True
    return False
