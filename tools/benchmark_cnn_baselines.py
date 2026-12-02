"""Standard deep CNN backbone baselines vs lightweight ArrowheadNet.

Compares our 49K-param (204.7 KB, pure-NumPy) ArrowheadNet against standard
torchvision backbones trained and evaluated on the exact same fixed-seed
multi-renderer arrowhead benchmark:
  1. ArrowheadNet (Ours, 6-ch Canonical Dual-Scale)
  2. MobileNetV3-Small (6-ch Canonical Dual-Scale)
  3. ResNet-18 (6-ch Canonical Dual-Scale)
  4. ResNet-18 (Raw Axis-Aligned RGB crop, no rotation/stroke-width canonicalization)

Reports accuracy, deployment-point Precision/Recall/F1, Border-Tail FPR,
median tip error, parameter count, weight footprint (MB), and single-endpoint
CPU inference latency (ms).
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
import torchvision.models as tvm

from ablate_arrowhead_net import ConfigurableArrowheadNet
from recovery_arrowhead_net import DEFAULT_WEIGHTS, PATCH_SIZE, SCALE_SPECS, ArrowheadNet, extract_endpoint_patch
from train_arrowhead_net import PALETTE, _draw_arrowhead, _draw_dashed_line, _draw_node_at


def _synthesize_dual_view(rng: np.random.Generator):
    """Return both canonical (6,48,48) patch and raw axis-aligned RGB (3,48,48) crop."""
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
    color = tuple(int(np.clip(c + rng.integers(-12, 13), 0, 240)) for c in base_color)
    dash_len = float(rng.uniform(2.5, 8.0)) * w
    gap_len = float(rng.uniform(1.8, 5.5)) * w

    u_cls = float(rng.random())
    label = 1 if u_cls < 0.42 else (0 if u_cls < 0.84 else 2)
    tip_true = origin_true.copy()
    is_border_tail = False

    if label == 1:
        tip_ahead_w = float(rng.uniform(1.5, 22.0))
        tip_lat_w = float(rng.uniform(-1.5, 1.5))
        tip_true = origin_true + (tip_ahead_w * w) * axis + (tip_lat_w * w) * normal
        if rng.random() < 0.80:
            _draw_node_at(img, tip_true + float(rng.uniform(-0.8, 2.5)) * w * axis, axis, w, rng)
        shaft_start = origin_true - 42.0 * w * axis
        hr = math.radians(math.degrees(angle) + float(rng.uniform(-14.0, 14.0)))
        head_axis = np.array([math.cos(hr), math.sin(hr)], dtype=np.float64)
        head_len = _draw_arrowhead(img, tip_true, head_axis, w, color, rng)
        _draw_dashed_line(img, shaft_start, tip_true - 0.65 * head_len * head_axis, color, w, dash_len, gap_len, phase=float(rng.uniform(0, dash_len)))
        _draw_dashed_line(img, origin_true - dash_len * axis, origin_true, color, w, dash_len, gap_len)
    elif label == 2:
        rev_tip = origin_true + float(rng.uniform(-3.0, 8.0)) * w * axis
        if rng.random() < 0.55:
            _draw_node_at(img, rev_tip + float(rng.uniform(4.0, 12.0)) * w * axis, axis, w, rng)
        _draw_arrowhead(img, rev_tip, -axis, w, color, rng)
        _draw_dashed_line(img, origin_true - 36.0 * w * axis, origin_true + 14.0 * w * axis, color, w, dash_len, gap_len)
    else:
        u_neg = float(rng.random())
        if u_neg < 0.50:
            is_border_tail = True
            gap_w = float(rng.uniform(-0.5, 22.0))
            _draw_node_at(img, origin_true + gap_w * w * axis, axis, w, rng)
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + gap_w * w * axis, color, w, dash_len, gap_len)
        elif u_neg < 0.65:
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + float(rng.uniform(-1.0, 18.0)) * w * axis, color, w, dash_len, gap_len)
        elif u_neg < 0.80:
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + float(rng.uniform(0.0, 10.0)) * w * axis, color, w, dash_len, gap_len)
            cu = np.array([math.cos(angle + float(rng.uniform(0.6, 2.5))), math.sin(angle + float(rng.uniform(0.6, 2.5)))])
            cp = origin_true + float(rng.uniform(0.5, 14.0)) * w * axis
            cc = color if rng.random() < 0.5 else PALETTE[int(rng.integers(0, len(PALETTE)))]
            cv2.line(img, tuple(np.rint(cp - 25 * w * cu).astype(int)), tuple(np.rint(cp + 25 * w * cu).astype(int)), cc, max(1, int(round(w * 1.1))), cv2.LINE_AA)
        elif u_neg < 0.90:
            ts = 1.0 if rng.random() < 0.5 else -1.0
            corner = origin_true + float(rng.uniform(0.0, 10.0)) * w * axis
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, corner, color, w, dash_len, gap_len)
            _draw_dashed_line(img, corner, corner + ts * 30.0 * w * normal, color, w, dash_len, gap_len)
        else:
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true, color, w, dash_len, gap_len)
            pos = origin_true + float(rng.uniform(1.0, 12.0)) * w * axis + float(rng.uniform(-4.0, 4.0)) * w * normal
            cv2.putText(img, str(rng.choice(["A", "V", ">", "<", "X"])), tuple(np.rint(pos).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.35, 0.85)) * w / 2.0, color, max(1, int(round(w * 0.8))), cv2.LINE_AA)

    if rng.random() < 0.30:
        c_ang = angle + float(rng.uniform(0.45, 2.7))
        cu = np.array([math.cos(c_ang), math.sin(c_ang)])
        cp = origin_true + float(rng.uniform(-6.0, 12.0)) * w * axis + float(rng.uniform(-8.0, 8.0)) * w * normal
        cc = PALETTE[int(rng.integers(0, len(PALETTE)))]
        cv2.line(img, tuple(np.rint(cp - 30 * w * cu).astype(int)), tuple(np.rint(cp + 30 * w * cu).astype(int)), cc, max(1, int(round(w))), cv2.LINE_AA)

    native_rgb = cv2.resize(img, (size // ss, size // ss), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.25:
        native_rgb = cv2.GaussianBlur(native_rgb, (3, 3), float(rng.uniform(0.3, 0.7)))

    origin_q = (origin_true / ss) + np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)]) * w_native
    ang_err = math.radians(float(rng.uniform(-12.0, 12.0)))
    dir_q = np.array([math.cos(angle + ang_err), math.sin(angle + ang_err)], dtype=np.float64)
    w_q = w_native * float(rng.uniform(0.65, 1.45))
    route_col = tuple(int(np.clip(c + rng.integers(-16, 17), 0, 245)) for c in color) if rng.random() < 0.75 else None

    patch6 = extract_endpoint_patch(native_rgb, origin_q, dir_q, w_q, route_color=route_col, patch_size=PATCH_SIZE)

    # Raw axis-aligned RGB crop (fixed 64x64 px window centered at origin_q, resized to 48x48)
    nh, nw = native_rgb.shape[:2]
    cx, cy = int(round(origin_q[0])), int(round(origin_q[1]))
    half = 32
    raw_win = np.full((2 * half, 2 * half, 3), 255, dtype=np.uint8)
    sx0, sx1 = max(0, cx - half), min(nw, cx + half)
    sy0, sy1 = max(0, cy - half), min(nh, cy + half)
    raw_win[sy0 - (cy - half) : sy1 - (cy - half), sx0 - (cx - half) : sx1 - (cx - half)] = native_rgb[sy0:sy1, sx0:sx1]
    raw_rgb = cv2.resize(raw_win, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    raw_rgb = np.transpose(raw_rgb, (2, 0, 1))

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
    return patch6, raw_rgb, label, tip_norm, is_border_tail


class BackboneWrapper(nn.Module):
    def __init__(self, arch: str, in_channels: int):
        super().__init__()
        if arch == "resnet18":
            m = tvm.resnet18(weights=None)
            m.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
        elif arch == "mobilenet_v3_small":
            m = tvm.mobilenet_v3_small(weights=None)
            m.features[0][0] = nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False)
            feat_dim = m.classifier[0].in_features
            m.classifier = nn.Identity()
            self.backbone = m
        else:
            raise ValueError(arch)
        self.cls = nn.Linear(feat_dim, 3)
        self.tip = nn.Linear(feat_dim, 2)

    def forward(self, x):
        h = self.backbone(x)
        return self.cls(h), torch.tanh(self.tip(h))


def _generate(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x6 = np.empty((n, 6, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    x3 = np.empty((n, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    ys = np.empty((n,), dtype=np.int64)
    ts = np.empty((n, 2), dtype=np.float32)
    bt = np.empty((n,), dtype=bool)
    for i in range(n):
        x6[i], x3[i], ys[i], ts[i], bt[i] = _synthesize_dual_view(rng)
    return x6, x3, ys, ts, bt


def _run_model(name: str, model: nn.Module, tx, ty, tt, vx, vy, vt, vbt, *, epochs=12, batch_size=128, seed=20261205, lr=2e-3):
    torch.manual_seed(seed)
    n_params = sum(p.numel() for p in model.parameters())
    weight_mb = round(n_params * 4.0 / (1024 * 1024), 2)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty), torch.from_numpy(tt)), batch_size=batch_size, shuffle=True)
    vx_t = torch.from_numpy(vx)
    vy_t = torch.from_numpy(vy)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = -1.0, None
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for bx, by, bt in train_loader:
            opt.zero_grad()
            logits, ptip = model(bx)
            loss = F.cross_entropy(logits, by)
            pos = by == 1
            if pos.any():
                loss = loss + 2.0 * F.smooth_l1_loss(ptip[pos], bt[pos])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits, _ = model(vx_t)
            acc = float((logits.argmax(dim=1) == vy_t).float().mean())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, pred_tip = model(vx_t)
        probs = F.softmax(logits, dim=1).numpy()
        pred = logits.argmax(dim=1).numpy()
        pred_tip_np = pred_tip.numpy()

    # Measure single-endpoint CPU inference latency
    single = vx_t[:1]
    with torch.no_grad():
        for _ in range(5):
            model(single)
        t_inf = time.perf_counter()
        n_lat = 50
        for _ in range(n_lat):
            model(single)
        lat_ms = 1000.0 * (time.perf_counter() - t_inf) / n_lat

    p_fwd = probs[:, 1]
    p_other = np.maximum(probs[:, 0], probs[:, 2])
    det = (p_fwd >= 0.65) & ((p_fwd - p_other) >= 0.25)
    is_pos = vy == 1
    tp = int(np.sum(det & is_pos))
    fp = int(np.sum(det & ~is_pos))
    fn = int(np.sum(~det & is_pos))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    bt_fp = int(np.sum(det & vbt))
    bt_tot = int(np.sum(vbt))
    tip_err = float(np.median(np.linalg.norm(pred_tip_np[is_pos] - vt[is_pos], axis=1) * SCALE_SPECS[0][1]))

    res = dict(
        model=name,
        params=n_params,
        weight_mb=weight_mb,
        cpu_ms_per_endpoint=round(lat_ms, 2),
        val_acc_pct=round(100.0 * float(np.mean(pred == vy)), 2),
        det_precision_pct=round(100.0 * prec, 2),
        det_recall_pct=round(100.0 * rec, 2),
        det_f1_pct=round(100.0 * f1, 2),
        border_tail_fpr_pct=round(100.0 * bt_fp / max(bt_tot, 1), 2),
        med_tip_err_w=round(tip_err, 2),
        train_sec=round(time.time() - t0, 1),
    )
    print(
        f"[{name:36s}] params={n_params:8d} ({weight_mb:5.2f}MB) | {lat_ms:5.2f}ms | "
        f"Acc={res['val_acc_pct']:5.2f}% P={res['det_precision_pct']:5.2f}% R={res['det_recall_pct']:5.2f}% "
        f"F1={res['det_f1_pct']:5.2f}% | BT-FPR={res['border_tail_fpr_pct']:5.2f}% | TipErr={tip_err:.2f}w ({res['train_sec']}s)"
    )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-samples", type=int, default=4000)
    p.add_argument("--val-samples", type=int, default=1500)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--out", type=Path, default=Path("experiments/arrowhead-cnn-baselines.json"))
    args = p.parse_args()

    t0 = time.time()
    print(f"Generating shared dual-view dataset (train={args.train_samples}, val={args.val_samples})...")
    tx6, tx3, ty, tt, _ = _generate(args.train_samples, seed=20261211)
    vx6, vx3, vy, vt, vbt = _generate(args.val_samples, seed=20261298)
    print(f"Data ready in {time.time() - t0:.1f}s.")

    results = []
    # 1. Ours: ArrowheadNet (6-ch Canonical)
    ours = _run_model("ArrowheadNet (Ours, 6-ch Canonical)", ConfigurableArrowheadNet(6), tx6, ty, tt, vx6, vy, vt, vbt, epochs=args.epochs, lr=2.5e-3)
    # Also record pure-NumPy deployment footprint/latency
    np_net = ArrowheadNet(DEFAULT_WEIGHTS)
    for i in range(5):
        np_net.predict(vx6[i])
    t_np = time.perf_counter()
    for i in range(100):
        np_net.predict(vx6[i % len(vx6)])
    ours["numpy_exported_mb"] = round(DEFAULT_WEIGHTS.stat().st_size / (1024 * 1024), 3)
    ours["numpy_cpu_ms_per_endpoint"] = round(1000.0 * (time.perf_counter() - t_np) / 100, 2)
    results.append(ours)

    # 2. MobileNetV3-Small (6-ch Canonical)
    results.append(_run_model("MobileNetV3-Small (6-ch Canonical)", BackboneWrapper("mobilenet_v3_small", 6), tx6, ty, tt, vx6, vy, vt, vbt, epochs=args.epochs, lr=2e-3))

    # 3. ResNet-18 (6-ch Canonical)
    results.append(_run_model("ResNet-18 (6-ch Canonical)", BackboneWrapper("resnet18", 6), tx6, ty, tt, vx6, vy, vt, vbt, epochs=args.epochs, lr=1.5e-3))

    # 4. ResNet-18 (Raw Axis-Aligned RGB, no canonicalization)
    results.append(_run_model("ResNet-18 (Raw Axis-Aligned RGB)", BackboneWrapper("resnet18", 3), tx3, ty, tt, vx3, vy, vt, vbt, epochs=args.epochs, lr=1.5e-3))

    payload = dict(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        epochs=args.epochs,
        models=results,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved CNN baseline comparison to", args.out)


if __name__ == "__main__":
    main()
