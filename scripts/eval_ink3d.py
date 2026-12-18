#!/usr/bin/env python3
"""Reusable 3D Ink Detection benchmark & evaluation script (G0 / Progress Prize).

Implements:
- Exact Mann-Whitney ROC AUC (point AUC and band-max AUC for k=1..4 along normal)
- Best-threshold Dice & Dice@0.5
- Longest-stroke / readability proxy (connected-component span & character-blob run length)
- Built-in --self-test unit test on synthetic data
- Inference runners for official stos, ink_3d_dino_guided, and arbitrary saved .npz predictions
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

OFFSETS_9UM = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
SEGMENTS_0841 = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact Mann-Whitney ROC AUC with ties counted as 0.5 (matches PR #2877)."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def best_dice(probs: np.ndarray, ink: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute Dice@0.5 and best Dice across fixed + quantile thresholds."""
    ok = mask & np.isfinite(probs)
    p = probs[ok].astype(np.float64)
    y = ink[ok].astype(bool)
    if p.size == 0 or y.sum() == 0:
        return {"dice_05": float("nan"), "best_dice": float("nan"), "best_thresh": float("nan")}

    def _dice(th: float) -> float:
        pred = p >= th
        inter = float(np.logical_and(pred, y).sum())
        denom = float(pred.sum() + y.sum())
        return 2.0 * inter / denom if denom > 0 else 0.0

    d05 = _dice(0.5)
    grid = np.unique(
        np.concatenate([
            np.linspace(0.05, 0.95, 37),
            np.quantile(p, np.linspace(0.1, 0.95, 18)),
        ])
    )
    best_d, best_t = -1.0, 0.5
    for th in grid:
        d = _dice(float(th))
        if d > best_d:
            best_d, best_t = d, float(th)
    return {"dice_05": d05, "best_dice": best_d, "best_thresh": best_t}


def longest_stroke_metrics(probs_HW: np.ndarray, mask_HW: np.ndarray, thresh: float) -> dict[str, float | int]:
    """Compute connected-component longest stroke span and character-chain run length."""
    from scipy import ndimage

    bw = (probs_HW >= thresh) & mask_HW & np.isfinite(probs_HW)
    if not bw.any():
        return {"max_stroke_span_px": 0.0, "max_1d_run_px": 0, "max_char_run": 0}

    def _max_run_1d(arr: np.ndarray) -> int:
        best = 0
        for row in arr:
            if not row.any():
                continue
            padded = np.concatenate(([0], row.view(np.uint8), [0]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            if starts.size:
                best = max(best, int((ends - starts).max()))
        return best

    max_1d = max(_max_run_1d(bw), _max_run_1d(bw.T))

    lbl, n = ndimage.label(bw, structure=np.ones((3, 3), dtype=int))
    max_span = 0.0
    if n > 0:
        for sl in ndimage.find_objects(lbl):
            if sl is None:
                continue
            span = math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
            if span > max_span:
                max_span = span

    closed = ndimage.binary_closing(bw, structure=np.ones((3, 3), dtype=bool))
    clbl, cn = ndimage.label(closed, structure=np.ones((3, 3), dtype=int))
    boxes = []
    if cn > 0:
        for sl in ndimage.find_objects(clbl):
            if sl is None:
                continue
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            if 2 <= h <= 35 and 2 <= w <= 35:
                boxes.append((0.5 * (sl[0].start + sl[0].stop), 0.5 * (sl[1].start + sl[1].stop), h, w))

    boxes.sort(key=lambda b: b[0])
    rows: list[list[tuple[float, float, int, int]]] = []
    for b in boxes:
        placed = False
        for r in rows:
            if abs(b[0] - r[-1][0]) <= 14.0:
                r.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    max_char_run = 0
    for r in rows:
        r.sort(key=lambda b: b[1])
        run = 1
        for i in range(1, len(r)):
            gap = (r[i][1] - 0.5 * r[i][3]) - (r[i - 1][1] + 0.5 * r[i - 1][3])
            if gap <= 18.0:
                run += 1
            else:
                max_char_run = max(max_char_run, run)
                run = 1
        max_char_run = max(max_char_run, run)

    return {
        "max_stroke_span_px": round(float(max_span), 2),
        "max_1d_run_px": int(max_1d),
        "max_char_run": int(max_char_run),
    }


def score_band(
    band_OHW: np.ndarray,
    offsets: tuple[int, ...],
    ink_HW: np.ndarray,
    mask_HW: np.ndarray,
) -> dict[str, Any]:
    """Score a (O, H, W) normal-band probability prediction against ground truth."""
    off_to_idx = {o: i for i, o in enumerate(offsets)}
    if 0 not in off_to_idx:
        raise ValueError("offsets must include 0")
    p0 = band_OHW[off_to_idx[0]]
    ok = mask_HW & np.isfinite(p0)
    for i in range(len(offsets)):
        ok &= np.isfinite(band_OHW[i])

    out: dict[str, Any] = {
        "points": int(ok.sum()),
        "ink_fraction": round(float(ink_HW[ok].mean()), 4) if ok.any() else 0.0,
        "point_auc": round(roc_auc(p0[ok & ink_HW], p0[ok & ~ink_HW]), 5),
    }
    out["per_offset_auc"] = {
        str(o): round(roc_auc(band_OHW[i][ok & ink_HW], band_OHW[i][ok & ~ink_HW]), 5)
        for o, i in off_to_idx.items()
    }
    max_k = max(abs(o) for o in offsets)
    for k in range(1, max_k + 1):
        idxs = [i for i, o in enumerate(offsets) if abs(o) <= k]
        bmax = np.max(band_OHW[idxs], axis=0)
        out[f"band_max_k{k}_auc"] = round(roc_auc(bmax[ok & ink_HW], bmax[ok & ~ink_HW]), 5)

    bmax_full = np.max(band_OHW, axis=0)
    out["band_max_auc"] = out[f"band_max_k{max_k}_auc"]
    d_pt = best_dice(p0, ink_HW, ok)
    d_bm = best_dice(bmax_full, ink_HW, ok)
    out["point_dice_05"] = round(d_pt["dice_05"], 5)
    out["point_best_dice"] = round(d_pt["best_dice"], 5)
    out["point_best_thresh"] = round(d_pt["best_thresh"], 4)
    out["band_max_dice_05"] = round(d_bm["dice_05"], 5)
    out["band_max_best_dice"] = round(d_bm["best_dice"], 5)
    out["band_max_best_thresh"] = round(d_bm["best_thresh"], 4)
    out["stroke_point"] = longest_stroke_metrics(p0, ok, d_pt["best_thresh"])
    out["stroke_band_max"] = longest_stroke_metrics(bmax_full, ok, d_bm["best_thresh"])
    return out


def run_self_test() -> None:
    """Unit test all metrics on synthetic cases with exact analytical answers."""
    rng = np.random.default_rng(42)
    H, W = 64, 160
    mask = np.ones((H, W), dtype=bool)
    ink = np.zeros((H, W), dtype=bool)
    for k in range(12):
        x0 = 5 + k * 12
        ink[20:25, x0 : x0 + 5] = True

    offsets = OFFSETS_9UM
    band_perf = np.full((len(offsets), H, W), 0.1, dtype=np.float32)
    band_perf[offsets.index(0)][ink] = 0.9
    r1 = score_band(band_perf, offsets, ink, mask)
    assert abs(r1["point_auc"] - 1.0) < 1e-6, r1
    assert abs(r1["band_max_auc"] - 1.0) < 1e-6, r1
    assert abs(r1["point_best_dice"] - 1.0) < 1e-6, r1
    assert r1["stroke_point"]["max_char_run"] == 12, r1["stroke_point"]

    band_shift = rng.uniform(0.0, 0.2, size=(len(offsets), H, W)).astype(np.float32)
    band_shift[offsets.index(2)][ink] = 0.95
    r2 = score_band(band_shift, offsets, ink, mask)
    assert 0.40 <= r2["point_auc"] <= 0.60, r2
    assert 0.40 <= r2["band_max_k1_auc"] <= 0.60, r2
    assert abs(r2["band_max_k2_auc"] - 1.0) < 1e-6, r2
    assert abs(r2["band_max_auc"] - 1.0) < 1e-6, r2

    band_inv = np.full((len(offsets), H, W), 0.9, dtype=np.float32)
    band_inv[:, ink] = 0.1
    r3 = score_band(band_inv, offsets, ink, mask)
    assert abs(r3["point_auc"] - 0.0) < 1e-6, r3

    print("SELF-TEST PASSED:", json.dumps({
        "perfect_auc": r1["point_auc"],
        "shifted_pt": r2["point_auc"],
        "shifted_k2": r2["band_max_k2_auc"],
        "inverted_auc": r3["point_auc"],
        "char_run": r1["stroke_point"]["max_char_run"],
    }))


def _infer_points_stos(model, volume, pts_zyx_P3: np.ndarray, *, batch_size: int, step: int, device, use_autocast: bool) -> np.ndarray:
    import torch
    from vesuvius.ink_detection.stos.data import normalize_raw_ct
    from vesuvius.ink_detection.stos.infer import _read_aligned_windows
    from vesuvius.ink_detection.stos.model import ink_logits, sample_field

    side = model.config.view_side
    stride = model.config.field_stride
    reach_scalar = float(side - stride)
    P = len(pts_zyx_P3)

    cell_P3 = np.floor(pts_zyx_P3 / step).astype(np.int64)
    rem_P3 = pts_zyx_P3 - step * cell_P3
    max_back = int(reach_scalar) // step
    cell_min_3 = cell_P3.min(axis=0)
    cell_max_3 = cell_P3.max(axis=0)
    cell_span_3 = cell_max_3 - cell_min_3 + 1
    c_stride_y = int(cell_span_3[2]) + 1
    c_stride_z = (int(cell_span_3[1]) + 1) * c_stride_y

    def _pack(coords_N3, origin_3, sy, sz):
        s_N3 = coords_N3 - origin_3
        return (s_N3[:, 0] * sz + s_N3[:, 1] * sy + s_N3[:, 2]).astype(np.int64)

    cell_keys_P = _pack(cell_P3, cell_min_3, c_stride_y, c_stride_z)
    order_P = np.argsort(cell_keys_P, kind="stable")
    sorted_keys_P = cell_keys_P[order_P]
    pts_sorted_P3 = pts_zyx_P3[order_P]

    win_min_3 = cell_min_3 - max_back
    w_stride_y = int(cell_span_3[2]) + max_back + 1
    w_stride_z = (int(cell_span_3[1]) + max_back + 1) * w_stride_y
    win_key_parts = []
    for dz in range(-max_back, 1):
        ok_z = rem_P3[:, 0] <= reach_scalar + dz * step
        if not ok_z.any(): continue
        for dy in range(-max_back, 1):
            ok_zy = ok_z & (rem_P3[:, 1] <= reach_scalar + dy * step)
            if not ok_zy.any(): continue
            for dx in range(-max_back, 1):
                ok = ok_zy & (rem_P3[:, 2] <= reach_scalar + dx * step)
                if not ok.any(): continue
                w_K3 = cell_P3[ok] + np.array([dz, dy, dx], dtype=np.int64)
                win_key_parts.append(np.unique(_pack(w_K3, win_min_3, w_stride_y, w_stride_z)))
    uniq_win_keys = np.unique(np.concatenate(win_key_parts))
    wz = uniq_win_keys // w_stride_z
    wrem = uniq_win_keys - wz * w_stride_z
    wy = wrem // w_stride_y
    wx = wrem - wy * w_stride_y
    windows_U3 = np.stack([wz, wy, wx], axis=1) + win_min_3

    fwd_offsets_F3 = np.array(
        [[dz, dy, dx] for dz in range(max_back + 1) for dy in range(max_back + 1) for dx in range(max_back + 1)],
        dtype=np.int64,
    )
    F_count = len(fwd_offsets_F3)
    total_P = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    sigma = side / 8.0
    half = (side - 1) / 2.0

    with torch.no_grad():
        for i in range(0, len(windows_U3), batch_size):
            batch_w = windows_U3[i : i + batch_size]
            B = len(batch_w)
            origins = [(int(w[0] * step), int(w[1] * step), int(w[2] * step)) for w in batch_w]
            raw_BDHW, valid_BDHW = _read_aligned_windows(volume, origins, side, device)
            if not valid_BDHW.any():
                continue
            ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_BDHW, valid_BDHW)
            field_BCDHW = field_BCDHW.float()

            cand = batch_w[:, None, :] + fwd_offsets_F3[None, :, :]
            in_b = ((cand >= cell_min_3) & (cand <= cell_max_3)).all(axis=2)
            flat_in = np.flatnonzero(in_b.ravel())
            left = np.zeros(B * F_count, dtype=np.int64)
            right = np.zeros(B * F_count, dtype=np.int64)
            if len(flat_in) > 0:
                qk = _pack(cand.reshape(-1, 3)[flat_in], cell_min_3, c_stride_y, c_stride_z)
                left[flat_in] = np.searchsorted(sorted_keys_P, qk, side="left")
                right[flat_in] = np.searchsorted(sorted_keys_P, qk, side="right")
            left_2d = left.reshape(B, F_count)
            right_2d = right.reshape(B, F_count)

            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left_2d[k], right_2d[k]) if b > a]
                if not slices: continue
                pos_Q = np.concatenate(slices)
                origin_3 = np.array(origins[k], dtype=np.float64)
                vox_np = pts_sorted_P3[pos_Q] - origin_3
                inside = ((vox_np >= 0.0) & (vox_np <= reach_scalar)).all(axis=1)
                if not inside.any(): continue
                pos_I = pos_Q[inside]
                vox_np_I = vox_np[inside].astype(np.float32)
                vox_I = torch.from_numpy(vox_np_I).to(device)
                near = torch.floor(vox_I + 0.5).long().clamp(0, side - 1)
                seen = valid_BDHW[k, near[:, 0], near[:, 1], near[:, 2]]
                if not seen.any(): continue
                seen_np = seen.cpu().numpy()
                idx_S = order_P[pos_I[seen_np]]
                feat_SC = sample_field(field_BCDHW[k], vox_I[seen], stride)
                logit_S = ink_logits(model.ink, feat_SC).cpu().numpy().astype(np.float64)
                gauss_S = np.exp(-((vox_np_I[seen_np].astype(np.float64) - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                total_P[idx_S] += gauss_S * logit_S
                weight_P[idx_S] += gauss_S

    out_P = np.full(P, np.nan, dtype=np.float32)
    seen_P = weight_P > 0
    out_P[seen_P] = (1.0 / (1.0 + np.exp(-np.clip(total_P[seen_P] / weight_P[seen_P], -40.0, 40.0)))).astype(np.float32)
    return out_P


def _infer_points_dino(model, volume, pts_zyx_P3: np.ndarray, *, side: int, batch_size: int, step: int, device, use_autocast: bool) -> np.ndarray:
    import torch
    from torch.nn import functional as F
    from vesuvius.ink_detection.volume_io import read_bboxes_with_padding

    P = len(pts_zyx_P3)
    reach_scalar = float(side - 1)
    cell_P3 = np.floor(pts_zyx_P3 / step).astype(np.int64)
    rem_P3 = pts_zyx_P3 - step * cell_P3
    max_back = int(reach_scalar) // step
    cell_min_3 = cell_P3.min(axis=0)
    cell_max_3 = cell_P3.max(axis=0)
    cell_span_3 = cell_max_3 - cell_min_3 + 1
    c_stride_y = int(cell_span_3[2]) + 1
    c_stride_z = (int(cell_span_3[1]) + 1) * c_stride_y

    def _pack(coords_N3, origin_3, sy, sz):
        s_N3 = coords_N3 - origin_3
        return (s_N3[:, 0] * sz + s_N3[:, 1] * sy + s_N3[:, 2]).astype(np.int64)

    cell_keys_P = _pack(cell_P3, cell_min_3, c_stride_y, c_stride_z)
    order_P = np.argsort(cell_keys_P, kind="stable")
    sorted_keys_P = cell_keys_P[order_P]
    pts_sorted_P3 = pts_zyx_P3[order_P]

    win_min_3 = cell_min_3 - max_back
    w_stride_y = int(cell_span_3[2]) + max_back + 1
    w_stride_z = (int(cell_span_3[1]) + max_back + 1) * w_stride_y
    win_key_parts = []
    for dz in range(-max_back, 1):
        ok_z = rem_P3[:, 0] <= reach_scalar + dz * step
        if not ok_z.any(): continue
        for dy in range(-max_back, 1):
            ok_zy = ok_z & (rem_P3[:, 1] <= reach_scalar + dy * step)
            if not ok_zy.any(): continue
            for dx in range(-max_back, 1):
                ok = ok_zy & (rem_P3[:, 2] <= reach_scalar + dx * step)
                if not ok.any(): continue
                w_K3 = cell_P3[ok] + np.array([dz, dy, dx], dtype=np.int64)
                win_key_parts.append(np.unique(_pack(w_K3, win_min_3, w_stride_y, w_stride_z)))
    uniq_win_keys = np.unique(np.concatenate(win_key_parts))
    wz = uniq_win_keys // w_stride_z
    wrem = uniq_win_keys - wz * w_stride_z
    wy = wrem // w_stride_y
    wx = wrem - wy * w_stride_y
    windows_U3 = np.stack([wz, wy, wx], axis=1) + win_min_3

    fwd_offsets_F3 = np.array(
        [[dz, dy, dx] for dz in range(max_back + 1) for dy in range(max_back + 1) for dx in range(max_back + 1)],
        dtype=np.int64,
    )
    F_count = len(fwd_offsets_F3)
    total_P = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    sigma = side / 8.0
    half = (side - 1) / 2.0

    with torch.no_grad():
        for i in range(0, len(windows_U3), batch_size):
            batch_w = windows_U3[i : i + batch_size]
            B = len(batch_w)
            origins = [(int(w[0] * step), int(w[1] * step), int(w[2] * step)) for w in batch_w]
            bboxes = [(sz, sy, sx, sz + side, sy + side, sx + side) for sz, sy, sx in origins]
            reads = read_bboxes_with_padding(volume, bboxes, fill_value=0)
            xs = []
            for arr, _ in reads:
                a = arr.astype(np.float32)
                lo, hi = np.percentile(a, [0.5, 99.5])
                if hi > lo:
                    a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
                else:
                    a = np.zeros_like(a)
                xs.append(np.asarray(a, dtype=np.float32))  # np.percentile returns float64 in numpy 2.x
            x_B1DHW = torch.from_numpy(np.stack(xs, axis=0))[:, None].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                out = model(x_B1DHW)
            logits_B1DHW = (out["ink"] if isinstance(out, dict) else out).float()

            cand = batch_w[:, None, :] + fwd_offsets_F3[None, :, :]
            in_b = ((cand >= cell_min_3) & (cand <= cell_max_3)).all(axis=2)
            flat_in = np.flatnonzero(in_b.ravel())
            left = np.zeros(B * F_count, dtype=np.int64)
            right = np.zeros(B * F_count, dtype=np.int64)
            if len(flat_in) > 0:
                qk = _pack(cand.reshape(-1, 3)[flat_in], cell_min_3, c_stride_y, c_stride_z)
                left[flat_in] = np.searchsorted(sorted_keys_P, qk, side="left")
                right[flat_in] = np.searchsorted(sorted_keys_P, qk, side="right")
            left_2d = left.reshape(B, F_count)
            right_2d = right.reshape(B, F_count)

            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left_2d[k], right_2d[k]) if b > a]
                if not slices: continue
                pos_Q = np.concatenate(slices)
                origin_3 = np.array(origins[k], dtype=np.float64)
                vox_np = pts_sorted_P3[pos_Q] - origin_3
                inside = ((vox_np >= 0.0) & (vox_np <= reach_scalar)).all(axis=1)
                if not inside.any(): continue
                pos_I = pos_Q[inside]
                vox_np_I = vox_np[inside].astype(np.float32)
                gx = 2.0 * vox_np_I[:, 2] / (side - 1.0) - 1.0
                gy = 2.0 * vox_np_I[:, 1] / (side - 1.0) - 1.0
                gz = 2.0 * vox_np_I[:, 0] / (side - 1.0) - 1.0
                grid = torch.from_numpy(np.stack([gx, gy, gz], axis=-1)).to(device).view(1, 1, 1, -1, 3)
                samp = F.grid_sample(logits_B1DHW[k : k + 1], grid, mode="bilinear", align_corners=True)
                logit_S = samp.view(-1).cpu().numpy().astype(np.float64)
                idx_S = order_P[pos_I]
                gauss_S = np.exp(-((vox_np_I.astype(np.float64) - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                total_P[idx_S] += gauss_S * logit_S
                weight_P[idx_S] += gauss_S

    out_P = np.full(P, np.nan, dtype=np.float32)
    seen_P = weight_P > 0
    out_P[seen_P] = (1.0 / (1.0 + np.exp(-np.clip(total_P[seen_P] / weight_P[seen_P], -40.0, 40.0)))).astype(np.float32)
    return out_P


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mode", choices=("stos", "dino", "pred-npz"), default=None)
    p.add_argument("--points-npz", type=Path, default=Path("/disk/ssd2/scrollprize-bot/s3d_v4/bench_0841/points_0841_9um.npz"))
    p.add_argument("--vol9", type=str, default="/disk/ssd2/scrollprize-bot/s3d_v4/bench_0841/vol9.zarr")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--pred-npz", type=Path, default=None)
    p.add_argument("--villa-src", type=str, default="/disk/ssd2/scrollprize-bot/s3d_v4/villa_new/vesuvius/src")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--step", type=int, default=64)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, default=None)
    p.add_argument("--out-preds", type=Path, default=None)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.mode is None:
        p.error("--mode is required unless --self-test is given")

    t0 = time.time()
    pts_data = np.load(args.points_npz)
    offsets = OFFSETS_9UM
    preds_to_save: dict[str, np.ndarray] = {}
    seg_scores: dict[str, dict[str, Any]] = {}

    if args.mode == "pred-npz":
        pred_data = np.load(args.pred_npz)
        for seg in SEGMENTS_0841:
            ink = pts_data[f"{seg}__ink"].astype(bool)
            mask = pts_data[f"{seg}__mask"].astype(bool)
            band = pred_data[f"{seg}__band"].astype(np.float32)
            seg_scores[seg] = score_band(band, offsets, ink, mask)
            print(seg, {k: v for k, v in seg_scores[seg].items() if k != "per_offset_auc"}, flush=True)
    else:
        sys.path.insert(0, args.villa_src)
        import torch
        from vesuvius.ink_detection.stos.data import try_open_raw_zarr

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        vol = try_open_raw_zarr(args.vol9, 0)
        assert vol is not None, f"Failed to open zarr at {args.vol9}"

        if args.mode == "stos":
            from vesuvius.ink_detection.stos.model import load_checkpoint
            model, ck = load_checkpoint(args.checkpoint, weights="teacher", device=device)
            model.eval()
            print(f"Loaded stos update={ck.get('update')} view_side={model.config.view_side} fs={model.config.field_stride}", flush=True)
        else:
            from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state
            from vesuvius.ink_detection.models.model import make_model
            payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            cfg = config_from_checkpoint(payload, source=str(args.checkpoint))
            model = make_model(cfg)
            wname = "ema_model" if "ema_model" in payload else "model"
            load_model_state(model, payload[wname])
            model = model.to(device).eval()
            torch.backends.cudnn.benchmark = False
            print(f"Loaded dino_guided weights={wname} side={args.side} step={args.step}", flush=True)

        for seg in SEGMENTS_0841:
            xyz = pts_data[f"{seg}__xyz9"].astype(np.float64)
            n9 = pts_data[f"{seg}__n9"].astype(np.float64)
            ink = pts_data[f"{seg}__ink"].astype(bool)
            mask = pts_data[f"{seg}__mask"].astype(bool)
            H, W = mask.shape
            ys, xs = np.where(mask)
            P = len(ys)
            base_xyz = xyz[ys, xs]
            base_n = n9[ys, xs]
            all_zyx = np.concatenate([(base_xyz + o * base_n)[:, ::-1] for o in offsets], axis=0)
            t_s = time.time()
            if args.mode == "stos":
                probs_OP = _infer_points_stos(
                    model, vol, all_zyx,
                    batch_size=args.batch_size,
                    step=model.config.view_side // 2,
                    device=device,
                    use_autocast=True,
                )
            else:
                probs_OP = _infer_points_dino(
                    model, vol, all_zyx,
                    side=args.side,
                    batch_size=args.batch_size,
                    step=args.step,
                    device=device,
                    use_autocast=True,
                )
            band = np.full((len(offsets), H, W), np.nan, dtype=np.float32)
            for oi in range(len(offsets)):
                band[oi, ys, xs] = probs_OP[oi * P : (oi + 1) * P]
            preds_to_save[f"{seg}__band"] = band
            seg_scores[seg] = score_band(band, offsets, ink, mask)
            print(
                f"{seg} ({time.time()-t_s:.1f}s): pt_auc={seg_scores[seg]['point_auc']:.4f} "
                f"bm_auc={seg_scores[seg]['band_max_auc']:.4f} "
                f"pt_dice={seg_scores[seg]['point_best_dice']:.4f} "
                f"bm_dice={seg_scores[seg]['band_max_best_dice']:.4f} "
                f"stroke={seg_scores[seg]['stroke_band_max']}",
                flush=True,
            )

    mean_keys = ["point_auc", "band_max_k1_auc", "band_max_k2_auc", "band_max_k3_auc", "band_max_k4_auc", "band_max_auc", "point_best_dice", "band_max_best_dice"]
    mean_scores = {k: round(float(np.mean([seg_scores[s][k] for s in SEGMENTS_0841])), 5) for k in mean_keys}
    summary = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint) if args.checkpoint else str(args.pred_npz),
        "elapsed_s": round(time.time() - t0, 1),
        "mean_over_segments": mean_scores,
        "segments": seg_scores,
    }
    print("MEAN OVER SEGMENTS:", json.dumps(mean_scores), flush=True)

    if args.out_preds and preds_to_save:
        args.out_preds.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_preds, **preds_to_save)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2))
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["segment", "points", "ink_fraction", "point_auc", "band_max_k1", "band_max_k2", "band_max_k3", "band_max_k4", "point_best_dice", "band_max_best_dice", "max_stroke_span_px", "max_char_run"])
            for s in SEGMENTS_0841:
                r = seg_scores[s]
                w.writerow([s, r["points"], r["ink_fraction"], r["point_auc"], r["band_max_k1_auc"], r["band_max_k2_auc"], r["band_max_k3_auc"], r["band_max_k4_auc"], r["point_best_dice"], r["band_max_best_dice"], r["stroke_band_max"]["max_stroke_span_px"], r["stroke_band_max"]["max_char_run"]])
            w.writerow(["MEAN", "", "", mean_scores["point_auc"], mean_scores["band_max_k1_auc"], mean_scores["band_max_k2_auc"], mean_scores["band_max_k3_auc"], mean_scores["band_max_k4_auc"], mean_scores["point_best_dice"], mean_scores["band_max_best_dice"], "", ""])


if __name__ == "__main__":
    main()
