"""Controlled internal design ablation for ArrowheadNet (Gap 3).

Evaluates 4 architectural / data-design variants on a shared fixed-seed
synthetic validation benchmark (including hard subsets: border-facing arrow
tails, long-range thin-stroke tips, and pastel/colored strokes) plus pure-NumPy
CPU inference latency and compressed weight size:

  1. Full (Dual-Scale 6-ch + Color Absorption + 50% Border-Tail Negs)
  2. w/o Dual-Scale (Tight-Scale 3-ch Only)
  3. w/o Color Absorption (4-ch Luminance + Shaft Prior Only)
  4. w/o Border-Tail Hard Negs (6-ch, naive 8% short-range border tails)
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
    extract_endpoint_patch,
)
from train_arrowhead_net import (
    PALETTE,
    _draw_arrowhead,
    _draw_dashed_line,
    _draw_node_at,
)


def synthesize_sample_configurable(
    rng: np.random.Generator,
    *,
    border_tail_prob: float = 0.50,
    border_tail_max_w: float = 22.0,
):
    """Same generator as train_arrowhead_net.synthesize_sample, returning metadata for subset eval."""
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

    pal_idx = int(rng.integers(0, len(PALETTE)))
    base_color = PALETTE[pal_idx]
    is_colored = pal_idx >= 3
    color = tuple(int(np.clip(c + rng.integers(-12, 13), 0, 240)) for c in base_color)
    dash_len = float(rng.uniform(2.5, 8.0)) * w
    gap_len = float(rng.uniform(1.8, 5.5)) * w

    u_cls = float(rng.random())
    if u_cls < 0.42:
        label = 1
    elif u_cls < 0.84:
        label = 0
    else:
        label = 2

    tip_true = origin_true.copy()
    tip_ahead_w = 0.0
    neg_subtype = "none"

    if label == 1:
        tip_ahead_w = float(rng.uniform(1.5, 22.0))
        tip_lat_w = float(rng.uniform(-1.5, 1.5))
        tip_true = origin_true + (tip_ahead_w * w) * axis + (tip_lat_w * w) * normal
        if rng.random() < 0.80:
            border_offset = float(rng.uniform(-0.8, 2.5)) * w
            _draw_node_at(img, tip_true + border_offset * axis, axis, w, rng)
        shaft_start = origin_true - 42.0 * w * axis
        head_turn = float(rng.uniform(-14.0, 14.0))
        hr = math.radians(math.degrees(angle) + head_turn)
        head_axis = np.array([math.cos(hr), math.sin(hr)], dtype=np.float64)
        head_len = _draw_arrowhead(img, tip_true, head_axis, w, color, rng)
        shaft_end = tip_true - (0.65 * head_len) * head_axis
        _draw_dashed_line(img, shaft_start, shaft_end, color, w, dash_len, gap_len, phase=float(rng.uniform(0, dash_len)))
        _draw_dashed_line(img, origin_true - dash_len * axis, origin_true, color, w, dash_len, gap_len)
    elif label == 2:
        rev_pos_w = float(rng.uniform(-3.0, 8.0))
        rev_tip = origin_true + (rev_pos_w * w) * axis
        if rng.random() < 0.55:
            _draw_node_at(img, rev_tip + float(rng.uniform(4.0, 12.0)) * w * axis, axis, w, rng)
        _draw_arrowhead(img, rev_tip, -axis, w, color, rng)
        _draw_dashed_line(img, origin_true - 36.0 * w * axis, origin_true + 14.0 * w * axis, color, w, dash_len, gap_len)
    else:
        u_neg = float(rng.random())
        if u_neg < border_tail_prob:
            neg_subtype = "border_tail"
            gap_w = float(rng.uniform(-0.5, border_tail_max_w))
            _draw_node_at(img, origin_true + gap_w * w * axis, axis, w, rng)
            _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + gap_w * w * axis, color, w, dash_len, gap_len)
        else:
            # Rescale remaining negative subtypes uniformly
            rem = (u_neg - border_tail_prob) / max(1.0 - border_tail_prob, 1e-6)
            if rem < 0.30:
                neg_subtype = "truncation"
                _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true + float(rng.uniform(-1.0, 18.0)) * w * axis, color, w, dash_len, gap_len)
            elif rem < 0.60:
                neg_subtype = "crossing"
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
            elif rem < 0.80:
                neg_subtype = "corner"
                turn_sign = 1.0 if rng.random() < 0.5 else -1.0
                corner = origin_true + float(rng.uniform(0.0, 10.0)) * w * axis
                _draw_dashed_line(img, origin_true - 42.0 * w * axis, corner, color, w, dash_len, gap_len)
                _draw_dashed_line(img, corner, corner + turn_sign * 30.0 * w * normal, color, w, dash_len, gap_len)
            else:
                neg_subtype = "text"
                _draw_dashed_line(img, origin_true - 42.0 * w * axis, origin_true, color, w, dash_len, gap_len)
                glyph = str(rng.choice(["A", "V", ">", "<", "X", "M", "0", "yes", "no"]))
                pos = origin_true + float(rng.uniform(1.0, 12.0)) * w * axis + float(rng.uniform(-4.0, 4.0)) * w * normal
                cv2.putText(img, glyph, tuple(np.rint(pos).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                            float(rng.uniform(0.35, 0.85)) * w / 2.0, color, max(1, int(round(w * 0.8))), cv2.LINE_AA)

    if rng.random() < 0.30:
        c_ang = angle + float(rng.uniform(0.45, 2.7))
        cu = np.array([math.cos(c_ang), math.sin(c_ang)], dtype=np.float64)
        c_pt = origin_true + float(rng.uniform(-6.0, 12.0)) * w * axis + float(rng.uniform(-8.0, 8.0)) * w * normal
        c_col = PALETTE[int(rng.integers(0, len(PALETTE)))]
        cv2.line(img, tuple(np.rint(c_pt - 30 * w * cu).astype(int)),
                 tuple(np.rint(c_pt + 30 * w * cu).astype(int)), c_col, max(1, int(round(w * rng.uniform(0.8, 1.3)))), cv2.LINE_AA)

    native_rgb = cv2.resize(img, (size // ss, size // ss), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.25:
        native_rgb = cv2.GaussianBlur(native_rgb, (3, 3), float(rng.uniform(0.3, 0.7)))

    origin_q = (origin_true / ss) + np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)]) * w_native
    ang_err = math.radians(float(rng.uniform(-12.0, 12.0)))
    dir_q = np.array([math.cos(angle + ang_err), math.sin(angle + ang_err)], dtype=np.float64)
    w_q = w_native * float(rng.uniform(0.65, 1.45))
    route_col = tuple(int(np.clip(c + rng.integers(-16, 17), 0, 245)) for c in color) if rng.random() < 0.75 else None

    patch = extract_endpoint_patch(native_rgb, origin_q, dir_q, w_q, route_color=route_col, patch_size=PATCH_SIZE)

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

    meta = dict(
        neg_subtype=neg_subtype,
        tip_ahead_w=tip_ahead_w,
        is_colored=is_colored,
    )
    return patch, label, tip_norm, meta


class ConfigurableArrowheadNet(nn.Module):
    def __init__(self, in_channels: int = 6):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels, 16, 3, stride=2, padding=1)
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
        feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        h = F.relu(self.fc1(feat))
        return self.cls(h), torch.tanh(self.tip(h))


def generate_split(n: int, seed: int, *, border_tail_prob: float = 0.50, border_tail_max_w: float = 22.0):
    rng = np.random.default_rng(seed)
    xs = np.empty((n, 6, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    ys = np.empty((n,), dtype=np.int64)
    tips = np.empty((n, 2), dtype=np.float32)
    metas = []
    for i in range(n):
        xs[i], ys[i], tips[i], m = synthesize_sample_configurable(
            rng, border_tail_prob=border_tail_prob, border_tail_max_w=border_tail_max_w
        )
        metas.append(m)
    return xs, ys, tips, metas


def train_and_eval(
    name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_t: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_t: np.ndarray,
    val_metas: list[dict],
    channel_idx: list[int],
    *,
    epochs: int = 16,
    batch_size: int = 128,
    seed: int = 20261203,
) -> dict:
    torch.manual_seed(seed)
    tx = torch.from_numpy(train_x[:, channel_idx])
    ty = torch.from_numpy(train_y)
    tt = torch.from_numpy(train_t)
    vx = torch.from_numpy(val_x[:, channel_idx])
    vy = torch.from_numpy(val_y)
    vt = torch.from_numpy(val_t)

    train_loader = DataLoader(TensorDataset(tx, ty, tt), batch_size=batch_size, shuffle=True)
    model = ConfigurableArrowheadNet(in_channels=len(channel_idx))
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = -1.0
    best_state = None
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for bx, by, bt in train_loader:
            opt.zero_grad()
            logits, pred_tip = model(bx)
            loss_cls = F.cross_entropy(logits, by)
            pos = by == 1
            loss_tip = F.smooth_l1_loss(pred_tip[pos], bt[pos]) if pos.any() else 0.0
            (loss_cls + 2.0 * loss_tip).backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits, _ = model(vx)
            acc = float((logits.argmax(dim=1) == vy).float().mean())
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, pred_tip = model(vx)
        probs = F.softmax(logits, dim=1).numpy()
        pred = logits.argmax(dim=1).numpy()
        pred_tip_np = pred_tip.numpy()

    y_np = val_y
    t_np = val_t
    p_fwd = probs[:, 1]
    p_other = np.maximum(probs[:, 0], probs[:, 2])
    # Exact deployment operating point: p_fwd >= 0.65 and margin >= 0.25
    det = (p_fwd >= 0.65) & ((p_fwd - p_other) >= 0.25)
    is_pos = y_np == 1
    tp = int(np.sum(det & is_pos))
    fp = int(np.sum(det & ~is_pos))
    fn = int(np.sum(~det & is_pos))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    tip_errs = np.linalg.norm(pred_tip_np[is_pos] - t_np[is_pos], axis=1) * SCALE_SPECS[0][1]
    med_tip_err = float(np.median(tip_errs))

    # Hard-subset metrics
    is_border_tail = np.array([m["neg_subtype"] == "border_tail" for m in val_metas])
    border_tail_fp = int(np.sum(det & is_border_tail))
    border_tail_total = int(np.sum(is_border_tail))
    border_tail_fpr = border_tail_fp / max(border_tail_total, 1)

    is_long_pos = np.array([y_np[i] == 1 and val_metas[i]["tip_ahead_w"] >= 14.0 for i in range(len(val_metas))])
    long_pos_rec = float(np.sum(det & is_long_pos) / max(np.sum(is_long_pos), 1))

    is_colored_pos = np.array([y_np[i] == 1 and val_metas[i]["is_colored"] for i in range(len(val_metas))])
    colored_pos_rec = float(np.sum(det & is_colored_pos) / max(np.sum(is_colored_pos), 1))

    elapsed = time.time() - t0
    res = dict(
        variant=name,
        in_channels=len(channel_idx),
        params=n_params,
        val_acc_pct=round(100.0 * float(np.mean(pred == y_np)), 2),
        det_precision_pct=round(100.0 * prec, 2),
        det_recall_pct=round(100.0 * rec, 2),
        det_f1_pct=round(100.0 * f1, 2),
        tp=tp,
        fp=fp,
        fn=fn,
        border_tail_fp=border_tail_fp,
        border_tail_total=border_tail_total,
        border_tail_fpr_pct=round(100.0 * border_tail_fpr, 2),
        long_range_recall_pct=round(100.0 * long_pos_rec, 2),
        colored_recall_pct=round(100.0 * colored_pos_rec, 2),
        med_tip_err_w=round(med_tip_err, 2),
        train_sec=round(elapsed, 1),
    )
    print(
        f"[{name}] Acc={res['val_acc_pct']:.2f}% | P={res['det_precision_pct']:.2f}% "
        f"R={res['det_recall_pct']:.2f}% F1={res['det_f1_pct']:.2f}% | "
        f"BorderTail-FPR={res['border_tail_fpr_pct']:.2f}% ({border_tail_fp}/{border_tail_total}) | "
        f"LongRange-R={res['long_range_recall_pct']:.2f}% | Colored-R={res['colored_recall_pct']:.2f}% | "
        f"TipErr={res['med_tip_err_w']:.2f}w ({elapsed:.1f}s)"
    )
    return res


def benchmark_numpy_runtime(val_x: np.ndarray, n_iters: int = 200) -> dict:
    """Measure pure-NumPy CPU inference latency of shipped ArrowheadNet weights."""
    net = ArrowheadNet(DEFAULT_WEIGHTS)
    # Warmup
    for i in range(10):
        net.predict(val_x[i])
    t0 = time.perf_counter()
    for i in range(n_iters):
        net.predict(val_x[i % len(val_x)])
    dt = time.perf_counter() - t0
    return dict(
        weights_kb=round(DEFAULT_WEIGHTS.stat().st_size / 1024.0, 1),
        numpy_inference_ms_per_endpoint=round(1000.0 * dt / n_iters, 3),
        n_iters=n_iters,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-samples", type=int, default=6000)
    p.add_argument("--val-samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("experiments/arrowhead-net-ablation.json"))
    args = p.parse_args()

    t0 = time.time()
    print(f"Generating shared val set ({args.val_samples}) and full train set ({args.train_samples})...")
    val_x, val_y, val_t, val_metas = generate_split(args.val_samples, seed=20261299, border_tail_prob=0.50, border_tail_max_w=22.0)
    train_full_x, train_full_y, train_full_t, _ = generate_split(args.train_samples, seed=20261201, border_tail_prob=0.50, border_tail_max_w=22.0)
    print(f"Generating naive border-tail train set ({args.train_samples}, 8% border tails <= 7w)...")
    train_naive_x, train_naive_y, train_naive_t, _ = generate_split(args.train_samples, seed=20261202, border_tail_prob=0.08, border_tail_max_w=7.0)
    print(f"Data generation done in {time.time() - t0:.1f}s.")

    results = []
    # 1. Full model (6-ch: tight [color, luma, prior] + wide [color, luma, prior])
    results.append(train_and_eval(
        "Full (Dual-Scale + ColorAbs + 50% BorderNeg)",
        train_full_x, train_full_y, train_full_t,
        val_x, val_y, val_t, val_metas,
        channel_idx=[0, 1, 2, 3, 4, 5],
        epochs=args.epochs,
    ))
    # 2. w/o Dual-Scale (Tight-Scale 3-ch only)
    results.append(train_and_eval(
        "w/o Dual-Scale (Tight-Scale Only)",
        train_full_x, train_full_y, train_full_t,
        val_x, val_y, val_t, val_metas,
        channel_idx=[0, 1, 2],
        epochs=args.epochs,
    ))
    # 3. w/o Color Absorption (4-ch: luma + prior at tight & wide scales)
    results.append(train_and_eval(
        "w/o Color Absorption (Luma + Prior Only)",
        train_full_x, train_full_y, train_full_t,
        val_x, val_y, val_t, val_metas,
        channel_idx=[1, 2, 4, 5],
        epochs=args.epochs,
    ))
    # 4. w/o Border-Tail Hard Negs (8% border tails <= 7w)
    results.append(train_and_eval(
        "w/o Border-Tail Hard Negs (8% Naive)",
        train_naive_x, train_naive_y, train_naive_t,
        val_x, val_y, val_t, val_metas,
        channel_idx=[0, 1, 2, 3, 4, 5],
        epochs=args.epochs,
    ))

    runtime = benchmark_numpy_runtime(val_x)
    print(f"Shipped ArrowheadNet runtime: {runtime}")

    payload = dict(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        epochs=args.epochs,
        operating_point=dict(p_fwd_min=0.65, margin_min=0.25),
        runtime=runtime,
        variants=results,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ablation report to {args.out}")


if __name__ == "__main__":
    main()
