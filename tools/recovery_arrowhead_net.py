"""Native-resolution multi-scale learned arrowhead detector (pure-NumPy CPU inference).

Extracts rotation- and scale-normalized endpoint patches directly from the native
PNG image, runs a compact CNN exported to .npz weights (no PyTorch dependency at
inference time), and predicts:
  - 3-class probabilities: [no_arrowhead, forward_arrowhead, reversed_arrowhead]
  - normalized tip coordinates in the canonical frame, mapped back to analysis px.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def fit_native_transform(source_size, canvas_size, shift):
    """Pixel-center affine matching ImageOps.pad (identical to recovery_native.fit_transform)."""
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


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "arrowhead_net.npz"
PATCH_SIZE = 48
# Canonical window half-extents in units of native stroke width w:
# Tight scale covers [-5w, +25w] along +direction (center at +10w) and [-15w, +15w] across.
# Wide scale covers [-10w, +42w] along +direction (center at +16w) and [-26w, +26w] across.
SCALE_SPECS = (
    (10.0, 15.0),  # (center_ahead_w, half_extent_w) -> tight scale (30w x 30w)
    (16.0, 26.0),  # (center_ahead_w, half_extent_w) -> wide context (52w x 52w)
)


def _color_absorption_channel(rgb: np.ndarray, route_color) -> np.ndarray:
    """Continuous [0, 1] ink strength aligned with the shaft's chromatic direction."""
    rgb_f = rgb.astype(np.float32)
    luminance_ink = np.clip((255.0 - (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2])) / 255.0, 0.0, 1.0)
    if route_color is None:
        return luminance_ink
    absorption = 255.0 - rgb_f
    shaft = 255.0 - np.asarray(route_color, dtype=np.float32)
    denom = float(shaft @ shaft)
    if denom < 16.0:
        return luminance_ink
    strength = (absorption @ shaft) / denom
    residual = np.max(np.abs(absorption - strength[..., None] * shaft), axis=2)
    # Soft chromatic weight: 1.0 when tint matches within ~24, smoothly decays by ~64.
    tint_weight = np.clip(1.0 - np.maximum(0.0, residual - 20.0) / 48.0, 0.0, 1.0)
    matched = np.clip(strength, 0.0, 1.0) * tint_weight
    return matched.astype(np.float32)


def _luminance_ink_channel(rgb: np.ndarray) -> np.ndarray:
    """Continuous [0, 1] general dark ink intensity (captures borders and dark heads)."""
    rgb_f = rgb.astype(np.float32)
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    return np.clip((255.0 - gray) / 255.0, 0.0, 1.0).astype(np.float32)


@lru_cache(maxsize=8)
def _canonical_shaft_prior(patch_size: int, center_ahead_w: float, half_extent_w: float) -> np.ndarray:
    """Soft Gaussian strip along the incoming shaft ray (x <= origin_x, y ~ 0)."""
    coords = np.linspace(-half_extent_w, half_extent_w, patch_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    along = xx + center_ahead_w  # 0 at origin, negative along incoming shaft, positive ahead
    lateral = np.exp(-0.5 * (yy / 1.0) ** 2)
    axial = np.where(along <= 0.0, 1.0, np.exp(-0.5 * (along / 1.5) ** 2))
    return (lateral * axial).astype(np.float32)


def extract_endpoint_patch(
    native_rgb: np.ndarray,
    origin_native: np.ndarray,
    direction_native: np.ndarray,
    stroke_width_native: float,
    route_color=None,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Extract a (6, patch_size, patch_size) rotation- and scale-normalized patch."""
    origin = np.asarray(origin_native, dtype=np.float64)
    axis = np.asarray(direction_native, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    axis = axis / max(norm, 1e-8)
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    w = max(1.0, float(stroke_width_native))

    channels = []
    # Warp RGB patches with white border fill so out-of-frame pixels look like canvas.
    for center_ahead_w, half_extent_w in SCALE_SPECS:
        center = origin + (center_ahead_w * w) * axis
        step = (2.0 * half_extent_w * w) / max(patch_size - 1, 1)
        half_idx = (patch_size - 1) / 2.0
        # Build 2x3 affine matrix mapping output (col, row) -> input (x, y)
        # x = center[0] + (col - half_idx) * step * axis[0] + (row - half_idx) * step * normal[0]
        m00 = step * axis[0]
        m01 = step * normal[0]
        m02 = center[0] - half_idx * (m00 + m01)
        m10 = step * axis[1]
        m11 = step * normal[1]
        m12 = center[1] - half_idx * (m10 + m11)
        mat = np.array([[m00, m01, m02], [m10, m11, m12]], dtype=np.float32)
        warped = cv2.warpAffine(
            native_rgb,
            mat,
            (patch_size, patch_size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        ch_color = _color_absorption_channel(warped, route_color)
        ch_luma = _luminance_ink_channel(warped)
        ch_prior = _canonical_shaft_prior(patch_size, center_ahead_w, half_extent_w)
        channels.extend([ch_color, ch_luma, ch_prior])
    return np.stack(channels, axis=0).astype(np.float32)


def canonical_tip_to_native(
    tip_norm: np.ndarray,
    origin_native: np.ndarray,
    direction_native: np.ndarray,
    stroke_width_native: float,
) -> np.ndarray:
    """Map normalized tight-scale tip offset (dx_norm, dy_norm) in [-1, 1] to native (x, y)."""
    origin = np.asarray(origin_native, dtype=np.float64)
    axis = np.asarray(direction_native, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    w = max(1.0, float(stroke_width_native))
    center_ahead_w, half_extent_w = SCALE_SPECS[0]
    along_w = center_ahead_w + float(tip_norm[0]) * half_extent_w
    across_w = float(tip_norm[1]) * half_extent_w
    return origin + (along_w * w) * axis + (across_w * w) * normal


def _conv2d_s2_p1_relu(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 Conv2d (stride=2, padding=1) + ReLU for single sample (C, H, W)."""
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    out_h = (h + 1) // 2
    out_w = (w + 1) // 2
    # Extract 3x3 strided patches via slicing (only 9 slices, zero copy overhead vs full im2col)
    acc = np.broadcast_to(bias[:, None, None], (c_out, out_h, out_w)).copy()
    w_flat = weight.reshape(c_out, c_in, 9)
    idx = 0
    for dy in range(3):
        ys = slice(dy, dy + 2 * out_h, 2)
        for dx in range(3):
            xs = slice(dx, dx + 2 * out_w, 2)
            patch = padded[:, ys, xs]  # (c_in, out_h, out_w)
            acc += np.tensordot(w_flat[:, :, idx], patch, axes=([1], [0]))
            idx += 1
    np.maximum(acc, 0.0, out=acc)
    return acc


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class ArrowheadNet:
    """Pure-NumPy inference wrapper for the exported 4-layer arrowhead CNN."""

    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS):
        self.weights_path = Path(weights_path)
        data = np.load(self.weights_path)
        self.convs = [
            (data[f"conv{i}_w"].astype(np.float32), data[f"conv{i}_b"].astype(np.float32))
            for i in range(4)
        ]
        self.fc1_w = data["fc1_w"].astype(np.float32)
        self.fc1_b = data["fc1_b"].astype(np.float32)
        self.cls_w = data["cls_w"].astype(np.float32)
        self.cls_b = data["cls_b"].astype(np.float32)
        self.tip_w = data["tip_w"].astype(np.float32)
        self.tip_b = data["tip_b"].astype(np.float32)

    def predict(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (probs[3], tip_norm[2]) for a single (6, 48, 48) float32 patch."""
        x = patch.astype(np.float32, copy=False)
        for w, b in self.convs:
            x = _conv2d_s2_p1_relu(x, w, b)
        avg_pool = x.mean(axis=(1, 2))
        max_pool = x.max(axis=(1, 2))
        feat = np.concatenate([avg_pool, max_pool], axis=0)
        hidden = np.maximum(0.0, self.fc1_w @ feat + self.fc1_b)
        probs = _softmax(self.cls_w @ hidden + self.cls_b)
        tip_norm = np.tanh(self.tip_w @ hidden + self.tip_b)
        return probs, tip_norm


@lru_cache(maxsize=4)
def load_arrowhead_net(weights_path: str | None = None) -> ArrowheadNet:
    path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
    return ArrowheadNet(path)


def load_native_rgb(png_path: Path | str) -> np.ndarray:
    """Load PNG composited onto white background as RGB uint8 array (H, W, 3)."""
    with Image.open(png_path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(white)


def analysis_to_native_transform(native_shape_hw: tuple[int, int], inputs) -> tuple[np.ndarray, np.ndarray]:
    """Return (factor, offset) mapping native_xy * factor + offset = analysis_xy."""
    nh, nw = native_shape_hw
    ah, aw = inputs.ink.shape
    return fit_native_transform((nw, nh), (aw, ah), inputs.registration_shift_px)


def detect_arrowhead_learned(
    native_rgb: np.ndarray,
    inputs,
    route,
    origin_analysis: np.ndarray,
    direction_analysis: np.ndarray,
    *,
    threshold: float = 0.65,
    margin: float = 0.25,
    weights_path: Path | str | None = None,
) -> tuple[float, np.ndarray, dict] | None:
    """Detect a forward-pointing arrowhead at native resolution using ArrowheadNet.

    Returns (score, tip_analysis_xy, details) if confident forward arrowhead, else None.
    """
    factor, offset = analysis_to_native_transform(native_rgb.shape[:2], inputs)
    origin_native = (np.asarray(origin_analysis, dtype=np.float64) - offset) / factor
    dir_native = np.asarray(direction_analysis, dtype=np.float64) / factor
    dir_native /= max(float(np.linalg.norm(dir_native)), 1e-8)
    area_scale = float(np.sqrt(np.prod(factor)))
    width_native = max(1.0, float(route.stroke_width) / max(area_scale, 1e-6))

    patch = extract_endpoint_patch(
        native_rgb,
        origin_native,
        dir_native,
        width_native,
        route_color=getattr(route, "color", None),
    )
    net = load_arrowhead_net(None if weights_path is None else str(weights_path))
    probs, tip_norm = net.predict(patch)
    p_none, p_fwd, p_rev = float(probs[0]), float(probs[1]), float(probs[2])
    tip_native = canonical_tip_to_native(tip_norm, origin_native, dir_native, width_native)
    tip_analysis = tip_native * factor + offset
    details = dict(
        p_none=round(p_none, 4),
        p_forward=round(p_fwd, 4),
        p_reversed=round(p_rev, 4),
        width_native=round(width_native, 3),
        tip_analysis=tip_analysis.tolist(),
    )
    if p_fwd >= threshold and (p_fwd - max(p_none, p_rev)) >= margin:
        return p_fwd, tip_analysis, details
    return None
