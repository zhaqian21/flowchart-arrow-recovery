"""Train the lightweight native-resolution ArrowheadNet on synthetic multi-renderer scenes.

Generates zero-leakage procedural endpoint scenes covering Graphviz, PlantUML,
Mermaid, and FlowVQA arrowhead styles (filled triangles, PlantUML notched arrows,
open V-chevrons, hollow triangles) plus hard negatives (tails at node borders,
crossings, cluster corners, text distractors) and reversed arrowheads.

Exports BatchNorm-folded weights to tools/weights/arrowhead_net.npz for pure-NumPy
CPU inference (no PyTorch dependency at runtime).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from recovery_arrowhead_net import (
    DEFAULT_WEIGHTS,
    PATCH_SIZE,
    SCALE_SPECS,
    ArrowheadNet,
    canonical_tip_to_native,
    extract_endpoint_patch,
)


PALETTE = [
    (20, 20, 20),       # black / charcoal
    (55, 65, 81),       # dark slate
    (90, 90, 90),       # medium gray
    (194, 178, 240),    # pastel lavender (Graphviz FlowGen)
    (203, 155, 225),    # pastel purple (PlantUML FlowGen)
    (168, 0, 54),       # PlantUML classic maroon
    (52, 101, 164),     # steel blue
    (220, 53, 69),      # crimson red
    (40, 140, 90),      # forest green
    (217, 119, 6),      # amber orange
    (14, 116, 144),     # teal
    (124, 58, 237),     # vivid purple
]

FILL_PALETTE = [
    (255, 255, 255),
    (248, 250, 252),
    (254, 249, 195),    # PlantUML yellow
    (236, 236, 255),    # Mermaid lavender
    (219, 234, 254),    # light blue
    (220, 252, 231),    # light green
    (254, 226, 226),    # light pink
    (243, 232, 255),    # light violet
]


def _draw_dashed_line(img, p0, p1, color, thickness, dash_len, gap_len, phase=0.0):
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    delta = p1 - p0
    total = float(np.linalg.norm(delta))
    if total < 1e-3:
        return
    u = delta / total
    pos = phase
    while pos < total:
        end = min(total, pos + dash_len)
        if end > pos + 0.5:
            a = tuple(np.rint(p0 + pos * u).astype(int))
            b = tuple(np.rint(p0 + end * u).astype(int))
            cv2.line(img, a, b, color, max(1, int(round(thickness))), cv2.LINE_AA)
        pos += dash_len + gap_len


def _draw_node_at(img, anchor, axis, w, rng, *, is_filled=True):
    """Draw a node box/ellipse/diamond starting near anchor along +axis."""
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    depth = float(rng.uniform(14.0, 32.0)) * w
    half_span = float(rng.uniform(12.0, 28.0)) * w
    center = anchor + (0.5 * depth) * axis + float(rng.uniform(-4.0, 4.0)) * w * normal
    border_col = PALETTE[int(rng.integers(0, len(PALETTE)))]
    fill_col = FILL_PALETTE[int(rng.integers(0, len(FILL_PALETTE)))] if is_filled else (255, 255, 255)
    border_w = max(1, int(round(w * float(rng.uniform(0.8, 1.5)))))
    shape = int(rng.integers(0, 3))
    if shape == 0:
        # Oriented rectangle
        corners = np.array([
            center - 0.5 * depth * axis - half_span * normal,
            center + 0.5 * depth * axis - half_span * normal,
            center + 0.5 * depth * axis + half_span * normal,
            center - 0.5 * depth * axis + half_span * normal,
        ], dtype=np.float64)
        pts = np.rint(corners).astype(np.int32)
        cv2.fillConvexPoly(img, pts, fill_col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, border_col, border_w, cv2.LINE_AA)
    elif shape == 1:
        # Ellipse
        angle = math.degrees(math.atan2(axis[1], axis[0]))
        axes = (max(2, int(round(0.5 * depth))), max(2, int(round(half_span))))
        c_int = tuple(np.rint(center).astype(int))
        cv2.ellipse(img, c_int, axes, angle, 0, 360, fill_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, c_int, axes, angle, 0, 360, border_col, border_w, cv2.LINE_AA)
    else:
        # Diamond
        corners = np.array([
            center - 0.55 * depth * axis,
            center - half_span * normal,
            center + 0.55 * depth * axis,
            center + half_span * normal,
        ], dtype=np.float64)
        pts = np.rint(corners).astype(np.int32)
        cv2.fillConvexPoly(img, pts, fill_col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, border_col, border_w, cv2.LINE_AA)


def _draw_arrowhead(img, tip, axis, w, color, rng, style=None):
    """Draw one of 4 multi-renderer arrowhead styles pointing along +axis with apex at tip."""
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    if style is None:
        style = rng.choice(["filled_triangle", "notched_plantuml", "open_vee", "hollow_triangle"],
                           p=[0.38, 0.30, 0.20, 0.12])
    length = float(rng.uniform(4.2, 11.5)) * w
    aspect = float(rng.uniform(0.48, 1.05))
    breadth = max(2.6 * w, length * aspect)
    p_tip = tip
    p_left = tip - length * axis + 0.5 * breadth * normal
    p_right = tip - length * axis - 0.5 * breadth * normal

    if style == "filled_triangle":
        pts = np.rint(np.array([p_tip, p_left, p_right])).astype(np.int32)
        cv2.fillConvexPoly(img, pts, color, cv2.LINE_AA)
    elif style == "notched_plantuml":
        indent = float(rng.uniform(0.22, 0.50)) * length
        p_notch = tip - (length - indent) * axis
        pts = np.rint(np.array([p_tip, p_left, p_notch, p_right])).astype(np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    elif style == "open_vee":
        line_w = max(1, int(round(w * float(rng.uniform(0.9, 1.4)))))
        cv2.line(img, tuple(np.rint(p_left).astype(int)), tuple(np.rint(p_tip).astype(int)), color, line_w, cv2.LINE_AA)
        cv2.line(img, tuple(np.rint(p_right).astype(int)), tuple(np.rint(p_tip).astype(int)), color, line_w, cv2.LINE_AA)
    else:  # hollow_triangle
        pts = np.rint(np.array([p_tip, p_left, p_right])).astype(np.int32)
        cv2.fillConvexPoly(img, pts, (255, 255, 255), cv2.LINE_AA)
        line_w = max(1, int(round(w * float(rng.uniform(0.85, 1.3)))))
        cv2.polylines(img, [pts], True, color, line_w, cv2.LINE_AA)
    return length


def synthesize_sample(rng: np.random.Generator):
    """Return (patch[6,48,48], label_int, tip_norm[2])."""
    # Supersample 2x for realistic antialiasing on thin strokes
    ss = 2
    w_native = float(rng.uniform(1.0, 4.2))
    w = w_native * ss
    canvas_half = int(math.ceil(58.0 * w))
    size = 2 * canvas_half + 1
    img = np.full((size, size, 3), 255, dtype=np.uint8)

    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    axis = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    origin_true = np.array([canvas_half, canvas_half], dtype=np.float64)

    base_color = PALETTE[int(rng.integers(0, len(PALETTE)))]
    # Slight color jitter
    color = tuple(int(np.clip(c + rng.integers(-12, 13), 0, 240)) for c in base_color)
    dash_len = float(rng.uniform(2.5, 8.0)) * w
    gap_len = float(rng.uniform(1.8, 5.5)) * w

    # Choose class: 0 = negative/tail (42%), 1 = forward arrowhead (42%), 2 = reversed arrowhead (16%)
    u_cls = float(rng.random())
    if u_cls < 0.42:
        label = 1
    elif u_cls < 0.84:
        label = 0
    else:
        label = 2

    tip_true = origin_true.copy()

    if label == 1:
        # Forward arrowhead ahead of origin along +axis (covers up to 22w for thin PlantUML strokes)
        tip_ahead_w = float(rng.uniform(1.5, 22.0))
        tip_lat_w = float(rng.uniform(-1.5, 1.5))
        tip_true = origin_true + (tip_ahead_w * w) * axis + (tip_lat_w * w) * normal
        # Optional node box touching or just behind the tip
        if rng.random() < 0.80:
            border_offset = float(rng.uniform(-0.8, 2.5)) * w
            _draw_node_at(img, tip_true + border_offset * axis, axis, w, rng)
        # Draw incoming dashed shaft from far behind up to near the arrowhead base
        shaft_start = origin_true - 42.0 * w * axis
        head_turn = float(rng.uniform(-14.0, 14.0))
        hr = math.radians(math.degrees(angle) + head_turn)
        head_axis = np.array([math.cos(hr), math.sin(hr)], dtype=np.float64)
        head_len = _draw_arrowhead(img, tip_true, head_axis, w, color, rng)
        shaft_end = tip_true - (0.65 * head_len) * head_axis
        _draw_dashed_line(img, shaft_start, shaft_end, color, w, dash_len, gap_len, phase=float(rng.uniform(0, dash_len)))
        # Ensure at least one visible dash near origin_true
        _draw_dashed_line(img, origin_true - dash_len * axis, origin_true, color, w, dash_len, gap_len)

    elif label == 2:
        # Reversed arrowhead pointing backwards (-axis)
        rev_pos_w = float(rng.uniform(-3.0, 8.0))
        rev_tip = origin_true + (rev_pos_w * w) * axis
        if rng.random() < 0.55:
            _draw_node_at(img, rev_tip + float(rng.uniform(4.0, 12.0)) * w * axis, axis, w, rng)
        _draw_arrowhead(img, rev_tip, -axis, w, color, rng)
        _draw_dashed_line(img, origin_true - 36.0 * w * axis, origin_true + 14.0 * w * axis, color, w, dash_len, gap_len)

    else:
        # Hard negatives (no forward arrowhead): 50% are clean arrow tails facing a node
        # border over the EXACT same distance range as positives (prevents border shortcut!).
        u_neg = float(rng.random())
        if u_neg < 0.50:
            # Clean arrow tail leaving a node border (node is ahead along +axis, NO arrowhead!)
            gap_w = float(rng.uniform(-0.5, 22.0))
            _draw_node_at(img, origin_true + gap_w * w * axis, axis, w, rng)
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + gap_w * w * axis, color, w, dash_len, gap_len)
        elif u_neg < 0.65:
            # Mid-shaft truncation in whitespace
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + float(rng.uniform(-1.0, 18.0)) * w * axis, color, w, dash_len, gap_len)
        elif u_neg < 0.80:
            # Crossing / T-junction at endpoint (solid or dashed line crossing perpendicularly/diagonally)
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + float(rng.uniform(0.0, 10.0)) * w * axis, color, w, dash_len, gap_len)
            cross_ang = angle + float(rng.uniform(0.6, 2.5))
            cu = np.array([math.cos(cross_ang), math.sin(cross_ang)], dtype=np.float64)
            cross_pt = origin_true + float(rng.uniform(0.5, 14.0)) * w * axis
            cross_col = color if rng.random() < 0.5 else PALETTE[int(rng.integers(0, len(PALETTE)))]
            if rng.random() < 0.6:
                cv2.line(img, tuple(np.rint(cross_pt - 25 * w * cu).astype(int)),
                         tuple(np.rint(cross_pt + 25 * w * cu).astype(int)), cross_col, max(1, int(round(w * 1.1))), cv2.LINE_AA)
            else:
                _draw_dashed_line(img, cross_pt - 25 * w * cu, cross_pt + 25 * w * cu, cross_col, w, dash_len, gap_len)
        elif u_neg < 0.90:
            # Dashed cluster / subgraph 90-degree corner
            turn_sign = 1.0 if rng.random() < 0.5 else -1.0
            corner = origin_true + float(rng.uniform(0.0, 10.0)) * w * axis
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, corner, color, w, dash_len, gap_len)
            _draw_dashed_line(img, corner, corner + turn_sign * 30.0 * w * normal, color, w, dash_len, gap_len)
        else:
            # Text distractor near shaft end
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true, color, w, dash_len, gap_len)
            glyph = str(rng.choice(["A", "V", ">", "<", "X", "M", "0", "yes", "no"]))
            pos = origin_true + float(rng.uniform(1.0, 12.0)) * w * axis + float(rng.uniform(-4.0, 4.0)) * w * normal
            cv2.putText(img, glyph, tuple(np.rint(pos).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                        float(rng.uniform(0.35, 0.85)) * w / 2.0, color, max(1, int(round(w * 0.8))), cv2.LINE_AA)

    # Random crossing clutter in 30% of all samples (positive & negative)
    if rng.random() < 0.30:
        c_ang = angle + float(rng.uniform(0.45, 2.7))
        cu = np.array([math.cos(c_ang), math.sin(c_ang)], dtype=np.float64)
        c_pt = origin_true + float(rng.uniform(-6.0, 12.0)) * w * axis + float(rng.uniform(-8.0, 8.0)) * w * normal
        c_col = PALETTE[int(rng.integers(0, len(PALETTE)))]
        cv2.line(img, tuple(np.rint(c_pt - 30 * w * cu).astype(int)),
                 tuple(np.rint(c_pt + 30 * w * cu).astype(int)), c_col, max(1, int(round(w * rng.uniform(0.8, 1.3)))), cv2.LINE_AA)

    # Downsample 2x -> native resolution
    native_rgb = cv2.resize(img, (size // ss, size // ss), interpolation=cv2.INTER_AREA)
    # Optional slight blur / noise simulating real PNG compression or scaling
    if rng.random() < 0.25:
        native_rgb = cv2.GaussianBlur(native_rgb, (3, 3), float(rng.uniform(0.3, 0.7)))

    # Perturb queried origin, direction, stroke width, and route color slightly
    origin_q = (origin_true / ss) + np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)]) * w_native
    ang_err = math.radians(float(rng.uniform(-12.0, 12.0)))
    dir_q = np.array([math.cos(angle + ang_err), math.sin(angle + ang_err)], dtype=np.float64)
    w_q = w_native * float(rng.uniform(0.65, 1.45))
    route_col = tuple(int(np.clip(c + rng.integers(-16, 17), 0, 245)) for c in color) if rng.random() < 0.75 else None

    patch = extract_endpoint_patch(native_rgb, origin_q, dir_q, w_q, route_color=route_col, patch_size=PATCH_SIZE)

    # Compute ground-truth normalized tip offset in tight scale frame
    tip_native = tip_true / ss
    delta = tip_native - origin_q
    norm_q = np.array([-dir_q[1], dir_q[0]], dtype=np.float64)
    along_w = float(delta @ dir_q) / max(w_q, 1.0)
    across_w = float(delta @ norm_q) / max(w_q, 1.0)
    center_ahead_w, half_extent_w = SCALE_SPECS[0]
    tip_norm = np.array([
        np.clip((along_w - center_ahead_w) / half_extent_w, -0.98, 0.98),
        np.clip(across_w / half_extent_w, -0.98, 0.98),
    ], dtype=np.float32)
    return patch, label, tip_norm


class TorchArrowheadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv2d(6, 16, 3, stride=2, padding=1)
        self.bn0 = nn.BatchNorm2d(16)
        self.conv1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 48, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(48)
        self.conv3 = nn.Conv2d(48, 64, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(128, 64)
        self.cls = nn.Linear(64, 3)
        self.tip = nn.Linear(64, 2)

    def forward(self, x):
        x = F.relu(self.bn0(self.conv0(x)))
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        feat = torch.cat([avg_p, max_p], dim=1)
        h = F.relu(self.fc1(feat))
        return self.cls(h), torch.tanh(self.tip(h))


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = (b - mean) * scale + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def export_npz(model: TorchArrowheadNet, out_path: Path):
    model.eval()
    payload = {}
    for i, (conv, bn) in enumerate([
        (model.conv0, model.bn0),
        (model.conv1, model.bn1),
        (model.conv2, model.bn2),
        (model.conv3, model.bn3),
    ]):
        w, b = _fold_conv_bn(conv, bn)
        payload[f"conv{i}_w"] = w
        payload[f"conv{i}_b"] = b
    payload["fc1_w"] = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    payload["fc1_b"] = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    payload["cls_w"] = model.cls.weight.detach().cpu().numpy().astype(np.float32)
    payload["cls_b"] = model.cls.bias.detach().cpu().numpy().astype(np.float32)
    payload["tip_w"] = model.tip.weight.detach().cpu().numpy().astype(np.float32)
    payload["tip_b"] = model.tip.bias.detach().cpu().numpy().astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=8000, help="total synthetic samples (80/20 train/val)")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    args = p.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print(f"Synthesizing {args.samples} multi-renderer endpoint patches...")
    xs = np.empty((args.samples, 6, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    ys = np.empty((args.samples,), dtype=np.int64)
    tips = np.empty((args.samples, 2), dtype=np.float32)
    for i in range(args.samples):
        xs[i], ys[i], tips[i] = synthesize_sample(rng)
    print(f"Synthesis done in {time.time() - t0:.1f}s. Class counts:", np.bincount(ys).tolist())

    split = int(0.8 * args.samples)
    train_ds = TensorDataset(torch.from_numpy(xs[:split]), torch.from_numpy(ys[:split]), torch.from_numpy(tips[:split]))
    val_ds = TensorDataset(torch.from_numpy(xs[split:]), torch.from_numpy(ys[split:]), torch.from_numpy(tips[split:]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = TorchArrowheadNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by, bt in train_loader:
            opt.zero_grad()
            logits, pred_tip = model(bx)
            loss_cls = F.cross_entropy(logits, by)
            pos_mask = by == 1
            loss_tip = F.smooth_l1_loss(pred_tip[pos_mask], bt[pos_mask]) if pos_mask.any() else 0.0
            loss = loss_cls + 2.0 * loss_tip
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        correct, total = 0, 0
        tp, fp, fn = 0, 0, 0
        tip_errs = []
        with torch.no_grad():
            for bx, by, bt in val_loader:
                logits, pred_tip = model(bx)
                probs = F.softmax(logits, dim=1)
                pred = logits.argmax(dim=1)
                correct += int((pred == by).sum())
                total += len(by)
                # Evaluate operating point: p_fwd >= 0.65 and margin >= 0.25
                p_fwd = probs[:, 1]
                p_other = torch.maximum(probs[:, 0], probs[:, 2])
                det = (p_fwd >= 0.65) & ((p_fwd - p_other) >= 0.25)
                is_pos = by == 1
                tp += int((det & is_pos).sum())
                fp += int((det & ~is_pos).sum())
                fn += int((~det & is_pos).sum())
                if is_pos.any():
                    err_w = torch.linalg.norm(pred_tip[is_pos] - bt[is_pos], dim=1) * SCALE_SPECS[0][1]
                    tip_errs.extend(err_w.tolist())
        val_acc = correct / max(total, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        med_err = float(np.median(tip_errs)) if tip_errs else 0.0
        if epoch in (1, 4, 8, 12, args.epochs) or val_acc > best_val_acc:
            print(f"Epoch {epoch:2d}/{args.epochs} | val_acc={val_acc:.4f} | det P={prec:.4f} R={rec:.4f} (FP={fp}) | med_tip_err={med_err:.2f}w")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    export_npz(model, args.out)
    print(f"Exported weights to {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")

    # Verify exact numerical equivalence between PyTorch and pure-NumPy ArrowheadNet
    np_net = ArrowheadNet(args.out)
    model.eval()
    max_prob_diff, max_tip_diff = 0.0, 0.0
    with torch.no_grad():
        for i in range(split, split + 20):
            p_np, t_np = np_net.predict(xs[i])
            lg, tt = model(torch.from_numpy(xs[i:i+1]))
            p_pt = F.softmax(lg, dim=1)[0].numpy()
            t_pt = tt[0].numpy()
            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(p_np - p_pt))))
            max_tip_diff = max(max_tip_diff, float(np.max(np.abs(t_np - t_pt))))
    print(f"NumPy vs PyTorch max diff: probs={max_prob_diff:.2e}, tip={max_tip_diff:.2e}")
    assert max_prob_diff < 1e-4 and max_tip_diff < 1e-4, "NumPy export mismatch!"

    meta = dict(
        samples=args.samples,
        epochs=args.epochs,
        seed=args.seed,
        best_val_acc=round(best_val_acc, 4),
        weights_kb=round(args.out.stat().st_size / 1024, 1),
        numpy_max_prob_diff=max_prob_diff,
        elapsed_sec=round(time.time() - t0, 1),
    )
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Training summary saved to", meta_path)


if __name__ == "__main__":
    main()
