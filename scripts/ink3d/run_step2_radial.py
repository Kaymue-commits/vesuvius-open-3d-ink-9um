#!/usr/bin/env python3
"""Step 2: Unified Global Radial Direction Rule (Umbilicus Polarity s in {+1, -1})
Evaluates both s=+1 (outward) and s=-1 (inward) on all 3 PHerc0841 segments
with frozen official reader-v3 on GPU 3.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from koine_machines.inference.infer import build_repo_training_model_bundle, load_checkpoint_payload

SEGMENTS_0841 = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
OFFSETS_9UM = (-4, -3, -2, -1, 0, 1, 2, 3, 4)

TTA_MODES: dict[str, list[tuple[int, bool]]] = {
    "none": [(0, False)],
    "rot4": [(0, False), (1, False), (2, False), (3, False)],
    "d4": [
        (0, False), (1, False), (2, False), (3, False),
        (0, True),  (1, True),  (2, True),  (3, True),
    ],
}


def tta_forward(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    if k % 4 != 0:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def tta_inverse(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k % 4 != 0:
        y = torch.rot90(y, -k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def normalize_robust_gpu(slabs: torch.Tensor) -> torch.Tensor:
    B = slabs.shape[0]
    flat = slabs.reshape(B, -1)
    sub = flat[:, ::16]
    lo = torch.quantile(sub, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(sub, 0.99, dim=1, keepdim=True)
    clipped = torch.clamp(flat, lo, hi)
    sub_c = clipped[:, ::16]
    med = torch.median(sub_c, dim=1, keepdim=True).values
    mad = torch.median((sub_c - med).abs(), dim=1, keepdim=True).values
    scale = 1.4826 * mad
    std_pre = sub.std(dim=1, keepdim=True).clamp(min=1e-6)
    scale = torch.where(scale < 1e-6, std_pre, scale)
    out = (clipped - med) / scale
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape_as(slabs)


def read_crop_padded(vol, oz: int, oy: int, ox: int, side: int) -> np.ndarray:
    D, H, W = vol.shape
    z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
    z1, y1, x1 = min(D, oz + side), min(H, oy + side), min(W, ox + side)
    out = np.zeros((side, side, side), dtype=np.float32)
    if z1 > z0 and y1 > y0 and x1 > x0:
        out[z0 - oz : z1 - oz, y0 - oy : y1 - oy, x0 - ox : x1 - ox] = np.asarray(
            vol[z0:z1, y0:y1, x0:x1], dtype=np.float32
        )
    return out


def interp_w_to_3d(probs_w: torch.Tensor, ws: list[int], S: int) -> torch.Tensor:
    ink_rot = torch.zeros((S, S, S), dtype=torch.float32, device=probs_w.device)
    ink_rot[: ws[0] + 1] = probs_w[0]
    ink_rot[ws[-1] :] = probs_w[-1]
    n_w = len(ws)
    for i in range(n_w - 1):
        w0, w1 = ws[i], ws[i + 1]
        span = float(w1 - w0)
        for w in range(w0, w1):
            alpha = (w - w0) / span
            ink_rot[w] = (1.0 - alpha) * probs_w[i] + alpha * probs_w[i + 1]
    return ink_rot


class Umbilicus:
    def __init__(self, json_path: Path):
        data = json.loads(json_path.read_text())
        cpts = data["control_points"]
        self.zs = np.array([p["z"] for p in cpts], dtype=np.float64)
        self.us = np.array([p["x"] for p in cpts], dtype=np.float64)
        self.vs = np.array([p["y"] for p in cpts], dtype=np.float64)

    def radial_unit_zyx(self, z_c: float, y_c: float, x_c: float) -> tuple[np.ndarray, float]:
        u = float(np.interp(z_c, self.zs, self.us))
        v = float(np.interp(z_c, self.zs, self.vs))
        rx = x_c - u
        ry = y_c - v
        norm = float(np.hypot(rx, ry))
        if norm < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64), 0.0
        # Axis order is (z, y, x)
        return np.array([0.0, ry / norm, rx / norm], dtype=np.float64), norm


def predict_crop_radial(
    crop_zyx: np.ndarray,
    oz: int, oy: int, ox: int,
    umb: Umbilicus,
    reader: torch.nn.Module,
    device: torch.device,
    *,
    stride_w: int = 2,
    batch_size: int = 32,
    tta_mode: str = "none",
    q_thresh: float = 0.2,
    g1_cache: dict,
) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    S = crop_zyx.shape[0]
    crop_t = torch.from_numpy(crop_zyx)[None, None].to(device, non_blocking=True)

    # Structure tensor normal (same as Exp-C)
    ds = F.avg_pool3d(crop_t, kernel_size=3, stride=2, padding=1)
    ds = F.avg_pool3d(ds, kernel_size=3, stride=1, padding=1)[0, 0]
    sl = slice(8, -8)
    gz = 0.5 * (ds[2:, 1:-1, 1:-1] - ds[:-2, 1:-1, 1:-1])[sl, sl, sl]
    gy = 0.5 * (ds[1:-1, 2:, 1:-1] - ds[1:-1, :-2, 1:-1])[sl, sl, sl]
    gx = 0.5 * (ds[1:-1, 1:-1, 2:] - ds[1:-1, 1:-1, :-2])[sl, sl, sl]
    g = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=1)
    J = (g.T @ g) / max(g.shape[0], 1)
    _, eigvecs = torch.linalg.eigh(J)
    e_w = eigvecs[:, 2]
    # Canonical default sign
    if (e_w[0] < 0) or (e_w[0] == 0 and e_w[1] < 0) or (e_w[0] == 0 and e_w[1] == 0 and e_w[2] < 0):
        e_w = -e_w

    # ChatGPT Unified Global Radial Direction Rule
    half = (S - 1) / 2.0
    r_hat_np, r_norm = umb.radial_unit_zyx(oz + half, oy + half, ox + half)
    r_hat = torch.tensor(r_hat_np, dtype=torch.float32, device=device)
    q = float((e_w * r_hat).sum().item())
    low_conf = (r_norm < 1e-6) or (abs(q) < q_thresh)
    if not low_conf:
        # Orient e_w outward (s = +1): sign(q) * e_w
        if q < 0.0:
            e_w = -e_w

    e_u = eigvecs[:, 1]
    e_v = torch.linalg.cross(e_w, e_u)
    e_v = e_v / e_v.norm().clamp(min=1e-8)
    e_u = torch.linalg.cross(e_v, e_w)

    if S not in g1_cache:
        g1 = torch.arange(S, dtype=torch.float32, device=device) - half
        gw, gu, gv = torch.meshgrid(g1, g1, g1, indexing="ij")
        g1_cache[S] = (half, 2.0 / (S - 1), gw, gu, gv)
    half, norm_scale, gw, gu, gv = g1_cache[S]

    cz = half + gw * e_w[0] + gu * e_u[0] + gv * e_v[0]
    cy = half + gw * e_w[1] + gu * e_u[1] + gv * e_v[1]
    cx = half + gw * e_w[2] + gu * e_u[2] + gv * e_v[2]
    grid_fwd = torch.stack([cx * norm_scale - 1.0, cy * norm_scale - 1.0, cz * norm_scale - 1.0], dim=-1)[None]
    crop_rot = F.grid_sample(crop_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    ws = list(range(8, S - 8, stride_w))
    if ws[-1] != S - 9:
        ws.append(S - 9)
    n_w = len(ws)
    tta_ops = TTA_MODES[tta_mode]
    n_tta = float(len(tta_ops))

    # s = +1 (outward) uses slabs_n; s = -1 (inward) uses slabs_n flipped along W
    probs_s_pos = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)
    probs_s_neg = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)

    use_autocast = device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
        for bi in range(0, n_w, batch_size):
            b_ws = ws[bi : bi + batch_size]
            slabs = torch.stack([crop_rot[w - 8 : w + 9] for w in b_ws], dim=0)
            slabs_n = normalize_robust_gpu(slabs)
            slabs_rev = slabs_n.flip(dims=[1])

            logit_p = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            logit_n = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            for k, flp in tta_ops:
                xp = tta_forward(slabs_n, k, flp)
                xn = tta_forward(slabs_rev, k, flp)
                yp = reader(xp[:, None]).float()[:, 0]
                yn = reader(xn[:, None]).float()[:, 0]
                logit_p += tta_inverse(yp, k, flp)
                logit_n += tta_inverse(yn, k, flp)

            probs_s_pos[bi : bi + len(b_ws)] = torch.sigmoid(logit_p / n_tta)
            probs_s_neg[bi : bi + len(b_ws)] = torch.sigmoid(logit_n / n_tta)

    # Fixed inverse rotation: R^T
    pw = half + gw * e_w[0] + gu * e_w[1] + gv * e_w[2]
    pu = half + gw * e_u[0] + gu * e_u[1] + gv * e_u[2]
    pv = half + gw * e_v[0] + gu * e_v[1] + gv * e_v[2]
    grid_inv = torch.stack([pv * norm_scale - 1.0, pu * norm_scale - 1.0, pw * norm_scale - 1.0], dim=-1)[None]

    def inv_rot(pw_arr: torch.Tensor) -> torch.Tensor:
        rot3 = interp_w_to_3d(pw_arr, ws, S)
        return F.grid_sample(rot3[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    return inv_rot(probs_s_pos), inv_rot(probs_s_neg), q, low_conf


def infer_segment(vol, reader, umb, pts_zyx_P3, *, side, step, stride_w, batch_size, tta_mode, sigma_div, device, g1_cache):
    P = len(pts_zyx_P3)
    cells = np.unique(np.floor(pts_zyx_P3 / step).astype(np.int64), axis=0)
    max_back = (side - 1) // step
    wins = set()
    for c in cells:
        for dz in range(-max_back, 1):
            for dy in range(-max_back, 1):
                for dx in range(-max_back, 1):
                    wins.add((int(c[0] + dz), int(c[1] + dy), int(c[2] + dx)))
    active_wins = []
    for wz, wy, wx in sorted(wins):
        oz, oy, ox = wz * step, wy * step, wx * step
        inb = (
            (pts_zyx_P3[:, 0] >= oz) & (pts_zyx_P3[:, 0] <= oz + side - 1) &
            (pts_zyx_P3[:, 1] >= oy) & (pts_zyx_P3[:, 1] <= oy + side - 1) &
            (pts_zyx_P3[:, 2] >= ox) & (pts_zyx_P3[:, 2] <= ox + side - 1)
        )
        if inb.any():
            active_wins.append((oz, oy, ox, np.flatnonzero(inb)))

    sigma = side / sigma_div
    print(f"  Active windows: {len(active_wins)} (stride_w={stride_w}, tta={tta_mode}, bs={batch_size})", flush=True)
    tot_pos = np.zeros(P, dtype=np.float64)
    tot_neg = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    half = (side - 1) / 2.0
    norm_scale = 2.0 / (side - 1)

    qs = []
    n_low_conf = 0
    n_flipped = 0
    t0 = time.time()
    for wi, (oz, oy, ox, idxs) in enumerate(active_wins):
        crop = read_crop_padded(vol, oz, oy, ox, side)
        ink_pos, ink_neg, q, low_conf = predict_crop_radial(
            crop, oz, oy, ox, umb, reader, device,
            stride_w=stride_w, batch_size=batch_size, tta_mode=tta_mode, g1_cache=g1_cache
        )
        qs.append(q)
        if low_conf:
            n_low_conf += 1
        elif q < 0:
            n_flipped += 1

        vox = pts_zyx_P3[idxs] - np.array([oz, oy, ox], dtype=np.float64)
        vox_t = torch.from_numpy(vox.astype(np.float32)).to(device)
        g_pts = torch.stack([
            vox_t[:, 2] * norm_scale - 1.0,
            vox_t[:, 1] * norm_scale - 1.0,
            vox_t[:, 0] * norm_scale - 1.0,
        ], dim=-1).view(1, 1, 1, -1, 3)

        def samp(vol_t: torch.Tensor) -> np.ndarray:
            return F.grid_sample(vol_t[None, None], g_pts, mode="bilinear", padding_mode="border", align_corners=True).view(-1).cpu().numpy().astype(np.float64)

        gauss = np.exp(-((vox - half) ** 2) / (2.0 * sigma ** 2)).prod(axis=-1)
        tot_pos[idxs] += gauss * samp(ink_pos)
        tot_neg[idxs] += gauss * samp(ink_neg)
        weight_P[idxs] += gauss

        if (wi + 1) % 20 == 0 or (wi + 1) == len(active_wins):
            el = time.time() - t0
            rate = (wi + 1) / max(el, 1e-6)
            eta = (len(active_wins) - wi - 1) / max(rate, 1e-6)
            print(f"    win {wi+1}/{len(active_wins)} ({el:.1f}s, {el/(wi+1):.2f}s/win, ETA {eta:.0f}s)", flush=True)

    seen = weight_P > 0
    o_pos = np.full(P, np.nan, dtype=np.float32)
    o_neg = np.full(P, np.nan, dtype=np.float32)
    o_pos[seen] = (tot_pos[seen] / weight_P[seen]).astype(np.float32)
    o_neg[seen] = (tot_neg[seen] / weight_P[seen]).astype(np.float32)
    stats = {
        "windows": len(active_wins),
        "low_conf_windows": n_low_conf,
        "flipped_vs_canonical": n_flipped,
        "abs_q_mean": round(float(np.mean(np.abs(qs))), 4),
        "abs_q_min": round(float(np.min(np.abs(qs))), 4),
    }
    print(f"  Radial stats: {stats}", flush=True)
    return o_pos, o_neg, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("models/reader-v3/reader-v3.pth"))
    p.add_argument("--umbilicus", type=Path, default=Path("umbilicus_0841/umbilicus_grad_ray.json"))
    p.add_argument("--out-dir", type=Path, default=Path("step2_radial"))
    p.add_argument("--points-npz", type=Path, default=Path("bench_0841/points_0841_9um.npz"))
    p.add_argument("--vol9", type=str, default="bench_0841/vol9.zarr/0")
    p.add_argument("--side", type=int, default=256)
    p.add_argument("--step", type=int, default=160)
    p.add_argument("--stride-w", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--tta-mode", choices=tuple(TTA_MODES.keys()), default="none")
    p.add_argument("--sigma-div", type=float, default=12.0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    print(f"Step 2 Radial start: gpu={torch.cuda.get_device_name(0)} pci={torch.cuda.get_device_properties(0).pci_bus_id} stride_w={args.stride_w} tta={args.tta_mode} bs={args.batch_size}", flush=True)

    payload = load_checkpoint_payload(args.checkpoint)
    cm = build_repo_training_model_bundle(payload, args.checkpoint)
    reader = cm.model.to(device).eval()

    vol = zarr.open(args.vol9, mode="r")
    pts_data = np.load(args.points_npz)
    umb = Umbilicus(args.umbilicus)
    g1_cache: dict = {}
    preds_pos: dict[str, np.ndarray] = {}
    preds_neg: dict[str, np.ndarray] = {}
    all_stats: dict = {}

    t_all = time.time()
    for seg in SEGMENTS_0841:
        print(f"=== Segment {seg} ===", flush=True)
        xyz = pts_data[f"{seg}__xyz9"].astype(np.float64)
        n9 = pts_data[f"{seg}__n9"].astype(np.float64)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        H, W = mask.shape
        ys, xs = np.where(mask)
        P = len(ys)
        base_xyz = xyz[ys, xs]
        base_n = n9[ys, xs]
        all_zyx = np.concatenate([(base_xyz + o * base_n)[:, ::-1] for o in OFFSETS_9UM], axis=0)
        p_pos, p_neg, stats = infer_segment(
            vol, reader, umb, all_zyx,
            side=args.side, step=args.step, stride_w=args.stride_w, batch_size=args.batch_size,
            tta_mode=args.tta_mode, sigma_div=args.sigma_div, device=device, g1_cache=g1_cache,
        )
        all_stats[seg] = stats
        for store, arr in ((preds_pos, p_pos), (preds_neg, p_neg)):
            band = np.full((len(OFFSETS_9UM), H, W), np.nan, dtype=np.float32)
            for oi in range(len(OFFSETS_9UM)):
                band[oi, ys, xs] = arr[oi * P : (oi + 1) * P]
            store[f"{seg}__band"] = band

    np.savez_compressed(args.out_dir / "step2_s_pos1_preds.npz", **preds_pos)
    np.savez_compressed(args.out_dir / "step2_s_neg1_preds.npz", **preds_neg)
    elapsed = time.time() - t_all
    (args.out_dir / "step2_radial_stats.json").write_text(json.dumps({"elapsed_s": round(elapsed, 2), "segments": all_stats}, indent=2))
    print(f"Step 2 Radial DONE in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
