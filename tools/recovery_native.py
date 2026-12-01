"""Extract dashes in overlapping native PNG tiles, then map to the shared canvas."""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from recovery_inputs import _ink
from recovery_trace import Dash, _extract_dashes


def fit_transform(source_size, canvas_size, shift):
    """Pixel-center affine matching ImageOps.pad, including integer rounding."""
    iw, ih = source_size
    width, height = canvas_size
    if iw / ih > width / height:
        fitted = np.array([width, round(ih / iw * width)])
    else:
        fitted = np.array([round(iw / ih * height), height])
    if np.any(fitted == 0):
        raise ValueError("Image aspect ratio is too extreme for the analysis canvas")
    factor = fitted / [iw, ih]
    padding = np.array([round((width - fitted[0]) / 2), round((height - fitted[1]) / 2)])
    return factor, padding + np.asarray(shift) + (factor - 1) / 2


def extract_native(png, inputs, stages, tile_size=1024):
    """Keep each complete component exactly once, owned by its centroid's core."""
    if tile_size < 32:
        raise ValueError("tile_size must be at least 32 pixels")
    h, w = inputs.ink.shape
    with Image.open(png) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    iw, ih = white.size
    factor, offset = fit_transform(white.size, (w, h), inputs.registration_shift_px)
    # Preserve the same physical maximum dash extent and contrast window.
    max_extent = max(w, h) / (16 * min(factor))
    native_scale = inputs.scale / math.sqrt(float(np.prod(factor)))
    halo = math.ceil(max_extent) + max(1, round(2 * native_scale)) + 2
    mask = inputs.node_mask.astype("uint8")
    stages.update(components=0, rejected_components={}, native_tile_count=0,
                  native_overlap_dashes_discarded=0, native_image_size=[iw, ih],
                  native_to_analysis_scale=factor.tolist(), native_tile_core=tile_size)
    dashes = []
    for top in range(0, ih, tile_size):
        for left in range(0, iw, tile_size):
            right, bottom = min(iw, left + tile_size), min(ih, top + tile_size)
            x0, y0 = max(0, left - halo), max(0, top - halo)
            x1, y1 = min(iw, right + halo), min(ih, bottom + halo)
            rgb = np.asarray(white.crop((x0, y0, x1, y1)))
            xs = (np.arange(x0, x1, dtype="float32") * factor[0] + offset[0]).astype("float32")
            ys = (np.arange(y0, y1, dtype="float32") * factor[1] + offset[1]).astype("float32")
            mapped_x, mapped_y = np.meshgrid(xs, ys)
            node_mask = cv2.remap(mask, mapped_x, mapped_y, cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
            tile_stages = {}
            found = _extract_dashes(_ink(rgb, native_scale), node_mask, rgb, tile_stages,
                                    max_extent=max_extent,
                                    tile_edges=(x0 > 0, y0 > 0, x1 < iw, y1 < ih))
            stages["native_tile_count"] += 1
            stages["components"] += tile_stages["components"]
            for reason, count in tile_stages["rejected_components"].items():
                stages["rejected_components"][reason] = stages["rejected_components"].get(reason, 0) + count
            for dash in found:
                center = dash.center + [x0, y0]
                if not (left <= center[0] < right and top <= center[1] < bottom):
                    stages["native_overlap_dashes_discarded"] += 1
                    continue
                vector = dash.tangent * factor
                along_scale = float(np.linalg.norm(vector))
                dashes.append(Dash(center * factor + offset, vector / along_scale,
                                   dash.length * along_scale,
                                   dash.width * float(np.prod(factor)) / along_scale, dash.color))
    # Stable geometry order makes chunk size a memory/performance choice.
    dashes.sort(key=lambda dash: (dash.center[1], dash.center[0]))
    return dashes
