#!/usr/bin/env python3
"""Step 3: Genuine Curved-Sheet Unrolling (32^3 Local-Normal Height Map)
+ Sheet-Confined Gaussian Write-Back (sigma=1.5, truncated +-3 voxels).

Outputs two variants from the same frozen reader-v3 forward pass:
  A) curved_gauss: curved-coordinate Gaussian splat (sigma=1.5, trunc +-3)
  B) curved_peak_gauss: 1D w-axis sheet-peak localization + truncated Gaussian write-back (sigma=1.5, trunc +-3, 0 outside)

Samples OFFSETS_WIDE = (-12..+12) so we can compute both standard eval_ink3d (-4..+4)
and exact Sheet Localization (% mass in +-3 slab vs neighbor leakage in +-8..12).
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
OFFSETS_WIDE = tuple(range(-12, 13))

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
        return np.array([0.0, ry / norm, rx / norm], dtype=np.float64), norm


def gaussian_smooth_3d(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Separable 3D Gaussian smoothing on (1, C, D, H, W) tensor."""
    r = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    C = x.shape[1]
    kw = k1.view(1, 1, -1, 1, 1).expand(C, 1, -1, 1, 1)
    ku = k1.view(1, 1, 1, -1, 1).expand(C, 1, 1, -1, 1)
    kv = k1.view(1, 1, 1, 1, -1).expand(C, 1, 1, 1, -1)
    x = F.pad(x, (0, 0, 0, 0, r, r), mode="replicate")
    x = F.conv3d(x, kw, groups=C)
    x = F.pad(x, (0, 0, r, r, 0, 0), mode="replicate")
    x = F.conv3d(x, ku, groups=C)
    x = F.pad(x, (r, r, 0, 0, 0, 0), mode="replicate")
    x = F.conv3d(x, kv, groups=C)
    return x


def build_height_solver_cache(B: int, delta: float, lam_smooth: float, device: torch.device) -> dict:
    """Precompute static smoothness + anchor matrices for B x B height-map WLS."""
    N = B * B
    L = torch.zeros((N, N), dtype=torch.float32, device=device)
    # 2nd difference along u
    for i in range(1, B - 1):
        for j in range(B):
            row = torch.zeros(N, dtype=torch.float32, device=device)
            row[(i - 1) * B + j] = 1.0
            row[i * B + j] = -2.0
            row[(i + 1) * B + j] = 1.0
            L += torch.outer(row, row)
    # 2nd difference along v
    for i in range(B):
        for j in range(1, B - 1):
            row = torch.zeros(N, dtype=torch.float32, device=device)
            row[i * B + (j - 1)] = 1.0
            row[i * B + j] = -2.0
            row[i * B + (j + 1)] = 1.0
            L += torch.outer(row, row)
    # Center anchor (average of center 4 blocks = 0)
    c_row = torch.zeros(N, dtype=torch.float32, device=device)
    c0, c1 = B // 2 - 1, B // 2
    for ii in (c0, c1):
        for jj in (c0, c1):
            c_row[ii * B + jj] = 0.25
    A_base = lam_smooth * L + 100.0 * torch.outer(c_row, c_row) + 0.02 * torch.eye(N, device=device)
    return {"A_base": A_base, "B": B, "delta": delta}


def compute_local_normals_and_height(
    crop_rot: torch.Tensor,
    block: int = 32,
    smooth_sigma: float = 1.0,
    lam_smooth: float = 0.5,
    solver_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Inside crop_rot (S, S, S) aligned so global n_recto = (1, 0, 0):
    1) Compute 32^3 block structure-tensor normals -> (B, B, B, 3)
    2) Align every block normal sign to n_recto = (1, 0, 0)
    3) Confidence-weighted Gaussian smooth (~1 block) + re-normalize
    4) Solve local height map h(bw, u, v) anchored at crop center via WLS
    5) Interpolate to continuous (S, S, S) fields
    """
    S = crop_rot.shape[0]
    B = S // block
    dev = crop_rot.device

    # Light smoothing to suppress CT voxel noise before gradient
    sm = F.avg_pool3d(crop_rot[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    # Central differences (pad replicate so shape stays S, S, S)
    smp = F.pad(sm[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    gw = 0.5 * (smp[2:, 1:-1, 1:-1] - smp[:-2, 1:-1, 1:-1])
    gu = 0.5 * (smp[1:-1, 2:, 1:-1] - smp[1:-1, :-2, 1:-1])
    gv = 0.5 * (smp[1:-1, 1:-1, 2:] - smp[1:-1, 1:-1, :-2])

    # Reshape into (B, B, B, block, block, block), trim 2-vox border per block
    def blk(t: torch.Tensor) -> torch.Tensor:
        return t.view(B, block, B, block, B, block).permute(0, 2, 4, 1, 3, 5)[:, :, :, 2:-2, 2:-2, 2:-2].reshape(B * B * B, -1)

    bw_g = blk(gw)
    bu_g = blk(gu)
    bv_g = blk(gv)
    g = torch.stack([bw_g, bu_g, bv_g], dim=-1)  # (M, K, 3)
    J = torch.bmm(g.transpose(1, 2), g) / max(g.shape[1], 1)  # (M, 3, 3)
    eigvals, eigvecs = torch.linalg.eigh(J)  # ascending
    n_loc = eigvecs[:, :, 2]  # (M, 3)
    lam2 = eigvals[:, 2].clamp(min=0.0)
    lam1 = eigvals[:, 1].clamp(min=0.0)
    conf = ((lam2 - lam1) / (lam2 + 1e-6)).clamp(0.0, 1.0)

    # Align sign to global n_recto = (1, 0, 0)
    sign = torch.where(n_loc[:, 0:1] < 0.0, -1.0, 1.0)
    n_loc = n_loc * sign

    # Reshape to (1, 3, B, B, B) and (1, 1, B, B, B)
    n_grid = n_loc.view(B, B, B, 3).permute(3, 0, 1, 2)[None]
    c_grid = conf.view(1, 1, B, B, B)

    # Confidence-weighted Gaussian smoothing (~1 block spacing)
    prior = torch.tensor([1.0, 0.0, 0.0], device=dev).view(1, 3, 1, 1, 1) * 1e-2
    n_num = gaussian_smooth_3d(n_grid * c_grid, sigma=smooth_sigma) + prior
    n_sm = n_num / n_num.norm(dim=1, keepdim=True).clamp(min=1e-6)
    c_sm = gaussian_smooth_3d(c_grid, sigma=smooth_sigma)

    # Ensure positive n_w after smoothing
    n_sm = torch.where(n_sm[:, 0:1] < 0.0, -n_sm, n_sm)

    # Solve WLS height map h(bw, u, v) for each w-block bw in 0..B-1
    if solver_cache is None or solver_cache.get("B") != B:
        solver_cache = build_height_solver_cache(B, float(block), lam_smooth, dev)
    A_base = solver_cache["A_base"]
    delta = float(block)
    N = B * B

    h_blocks = torch.zeros((B, B, B), dtype=torch.float32, device=dev)
    nw_all = n_sm[0, 0]
    nu_all = n_sm[0, 1]
    nv_all = n_sm[0, 2]
    cw_all = c_sm[0, 0]

    for bw_i in range(B):
        nw = nw_all[bw_i]
        nu = nu_all[bw_i]
        nv = nv_all[bw_i]
        valid = (nw >= 0.45) & (cw_all[bw_i] >= 0.10)
        w_node = torch.where(valid, cw_all[bw_i], torch.zeros_like(nw))
        p = (-nu / nw.clamp(min=0.45)).clamp(-1.0, 1.0)
        q = (-nv / nw.clamp(min=0.45)).clamp(-1.0, 1.0)

        A = A_base.clone()
        rhs = torch.zeros(N, dtype=torch.float32, device=dev)

        # u-edges: (i, j) -> (i+1, j)
        for i in range(B - 1):
            for j in range(B):
                we = float(torch.sqrt(w_node[i, j] * w_node[i + 1, j]).item())
                if we > 1e-5:
                    target = delta * 0.5 * float((p[i, j] + p[i + 1, j]).item())
                    a_idx = i * B + j
                    b_idx = (i + 1) * B + j
                    A[a_idx, a_idx] += we
                    A[b_idx, b_idx] += we
                    A[a_idx, b_idx] -= we
                    A[b_idx, a_idx] -= we
                    rhs[a_idx] -= we * target
                    rhs[b_idx] += we * target

        # v-edges: (i, j) -> (i, j+1)
        for i in range(B):
            for j in range(B - 1):
                we = float(torch.sqrt(w_node[i, j] * w_node[i, j + 1]).item())
                if we > 1e-5:
                    target = delta * 0.5 * float((q[i, j] + q[i, j + 1]).item())
                    a_idx = i * B + j
                    b_idx = i * B + (j + 1)
                    A[a_idx, a_idx] += we
                    A[b_idx, b_idx] += we
                    A[a_idx, b_idx] -= we
                    A[b_idx, a_idx] -= we
                    rhs[a_idx] -= we * target
                    rhs[b_idx] += we * target

        h_sol = torch.linalg.solve(A, rhs).view(B, B)
        h_blocks[bw_i] = h_sol.clamp(-28.0, 28.0)

    # Interpolate h_blocks (1, 1, B, B, B) and n_sm (1, 3, B, B, B) to (S, S, S)
    h_full = F.interpolate(h_blocks[None, None], size=(S, S, S), mode="trilinear", align_corners=False)[0, 0]
    n_full = F.interpolate(n_sm, size=(S, S, S), mode="trilinear", align_corners=False)[0]
    n_full = n_full / n_full.norm(dim=0, keepdim=True).clamp(min=1e-6)
    return h_full, n_full, solver_cache


def sheet_confined_gaussian_writeback(
    probs_w: torch.Tensor,
    h_ws: torch.Tensor,
    ws: list[int],
    S: int,
    *,
    sigma: float = 1.5,
    trunc: int = 3,
    peak_only: bool = False,
    peak_radius_vox: int = 4,
) -> torch.Tensor:
    """Write-back predicted curved slabs P(n_w, S, S) onto w_surf = w0 + h_ws
    using truncated Gaussian kernel exp(-0.5*(dw/sigma)^2) for |dw|<=trunc, 0 outside.
    If peak_only=True, only 1D local maxima along w0 (within +-peak_radius_vox) are written back.
    """
    dev = probs_w.device
    n_w = len(ws)
    stride_w = ws[1] - ws[0] if n_w > 1 else 2

    if peak_only:
        # 1D local maxima along w0 axis
        r_idx = max(1, int(round(peak_radius_vox / max(stride_w, 1))))
        k = 2 * r_idx + 1
        # Reshape (n_w, S, S) -> (S*S, 1, n_w) for max_pool1d
        p_flat = probs_w.permute(1, 2, 0).reshape(S * S, 1, n_w)
        p_max = F.max_pool1d(p_flat, kernel_size=k, stride=1, padding=r_idx)
        is_peak = (p_flat >= p_max - 1e-7) & (p_flat > 0.05)
        p_use = torch.where(is_peak, p_flat, torch.zeros_like(p_flat)).reshape(S, S, n_w).permute(2, 0, 1)
    else:
        p_use = probs_w

    num = torch.zeros((S, S, S), dtype=torch.float32, device=dev)
    den = torch.zeros((S, S, S), dtype=torch.float32, device=dev)

    for i, w0 in enumerate(ws):
        p_slice = p_use[i]
        if peak_only and float(p_slice.max().item()) <= 0.0:
            continue
        w_surf = float(w0) + h_ws[i]  # (S, S)
        w_round = torch.round(w_surf).long()
        for off in range(-trunc, trunc + 1):
            w_idx = w_round + off
            inb = (w_idx >= 0) & (w_idx < S)
            w_clamped = w_idx.clamp(0, S - 1)
            dw = w_clamped.float() - w_surf
            g = torch.where(inb & (dw.abs() <= float(trunc)), torch.exp(-0.5 * (dw / sigma) ** 2), torch.zeros_like(dw))
            idx3 = w_clamped[None]  # (1, S, S)
            if peak_only:
                # For peak_only, write direct Gaussian-attenuated probability (max over peaks)
                val = (g * p_slice)[None]
                num.scatter_reduce_(0, idx3, val, reduce="amax", include_self=True)
            else:
                num.scatter_add_(0, idx3, (g * p_slice)[None])
                den.scatter_add_(0, idx3, g[None])

    if peak_only:
        return num
    return torch.where(den > 1e-6, num / den.clamp(min=1e-6), torch.zeros_like(num))


def predict_crop_curved(
    crop_zyx: np.ndarray,
    oz: int, oy: int, ox: int,
    umb: Umbilicus,
    polarity: int,
    reader: torch.nn.Module,
    device: torch.device,
    *,
    stride_w: int = 2,
    batch_size: int = 32,
    tta_mode: str = "none",
    q_thresh: float = 0.2,
    g1_cache: dict,
    solver_cache: dict | None,
) -> tuple[torch.Tensor, torch.Tensor, dict, float]:
    S = crop_zyx.shape[0]
    crop_t = torch.from_numpy(crop_zyx)[None, None].to(device, non_blocking=True)

    # 1. Global crop structure-tensor normal + umbilicus radial polarity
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
    if (e_w[0] < 0) or (e_w[0] == 0 and e_w[1] < 0) or (e_w[0] == 0 and e_w[1] == 0 and e_w[2] < 0):
        e_w = -e_w

    half = (S - 1) / 2.0
    r_hat_np, r_norm = umb.radial_unit_zyx(oz + half, oy + half, ox + half)
    r_hat = torch.tensor(r_hat_np, dtype=torch.float32, device=device)
    q = float((e_w * r_hat).sum().item())
    if r_norm >= 1e-6 and abs(q) >= q_thresh:
        sign_q = 1.0 if q >= 0.0 else -1.0
        if polarity * sign_q < 0.0:
            e_w = -e_w
    elif polarity < 0:
        e_w = -e_w

    e_u = eigvecs[:, 1]
    e_v = torch.linalg.cross(e_w, e_u)
    e_v = e_v / e_v.norm().clamp(min=1e-8)
    e_u = torch.linalg.cross(e_v, e_w)

    if S not in g1_cache:
        g1 = torch.arange(S, dtype=torch.float32, device=device) - half
        gw, gu, gv = torch.meshgrid(g1, g1, g1, indexing="ij")
        u2, v2 = torch.meshgrid(torch.arange(S, dtype=torch.float32, device=device),
                                torch.arange(S, dtype=torch.float32, device=device), indexing="ij")
        k_offs = torch.arange(-8, 9, dtype=torch.float32, device=device).view(17, 1, 1)
        g1_cache[S] = (half, 2.0 / (S - 1), gw, gu, gv, u2, v2, k_offs)
    half, norm_scale, gw, gu, gv, u2, v2, k_offs = g1_cache[S]

    # Forward rotate crop -> crop_rot (w, u, v) with n_recto = (1, 0, 0)
    cz = half + gw * e_w[0] + gu * e_u[0] + gv * e_v[0]
    cy = half + gw * e_w[1] + gu * e_u[1] + gv * e_v[1]
    cx = half + gw * e_w[2] + gu * e_u[2] + gv * e_v[2]
    grid_fwd = torch.stack([cx * norm_scale - 1.0, cy * norm_scale - 1.0, cz * norm_scale - 1.0], dim=-1)[None]
    crop_rot = F.grid_sample(crop_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    # 2. Local 32^3 normal field + WLS curved height map h(w, u, v)
    h_full, n_full, solver_cache = compute_local_normals_and_height(
        crop_rot, block=32, smooth_sigma=1.0, lam_smooth=0.5, solver_cache=solver_cache
    )
    h_std = float(h_full.std().item())

    # 3. Sample curved 17-slice slabs along local normal around w0 + h(w0, u, v)
    ws = list(range(8, S - 8, stride_w))
    if ws[-1] != S - 9:
        ws.append(S - 9)
    n_w = len(ws)
    tta_ops = TTA_MODES[tta_mode]
    n_tta = float(len(tta_ops))
    probs_w = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)
    h_ws = torch.stack([h_full[w0] for w0 in ws], dim=0)

    crop_rot_5d = crop_rot[None, None]
    use_autocast = device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
        for bi in range(0, n_w, batch_size):
            b_ws = ws[bi : bi + batch_size]
            slabs_list = []
            for w0 in b_ws:
                w_surf = float(w0) + h_full[w0]  # (S, S)
                nw = n_full[0, w0]
                nu = n_full[1, w0]
                nv = n_full[2, w0]
                wk = w_surf[None] + k_offs * nw[None]
                uk = u2[None] + k_offs * nu[None]
                vk = v2[None] + k_offs * nv[None]
                # grid_sample expects (x=v, y=u, z=w) in [-1, 1]
                g_slab = torch.stack([vk * norm_scale - 1.0, uk * norm_scale - 1.0, wk * norm_scale - 1.0], dim=-1)[None]
                slab = F.grid_sample(crop_rot_5d, g_slab, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
                slabs_list.append(slab)
            slabs = torch.stack(slabs_list, dim=0)  # (B, 17, S, S)
            slabs_n = normalize_robust_gpu(slabs)

            logit = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            for k, flp in tta_ops:
                x = tta_forward(slabs_n, k, flp)
                y = reader(x[:, None]).float()[:, 0]
                logit += tta_inverse(y, k, flp)
            probs_w[bi : bi + len(b_ws)] = torch.sigmoid(logit / n_tta)

    # 4. Sheet-confined Gaussian write-back (both Direct and Peak-Localized)
    rot_direct = sheet_confined_gaussian_writeback(probs_w, h_ws, ws, S, sigma=1.5, trunc=3, peak_only=False)
    rot_peak = sheet_confined_gaussian_writeback(probs_w, h_ws, ws, S, sigma=1.5, trunc=3, peak_only=True, peak_radius_vox=4)

    # 5. Fixed inverse rotation R^T
    pw = half + gw * e_w[0] + gu * e_w[1] + gv * e_w[2]
    pu = half + gw * e_u[0] + gu * e_u[1] + gv * e_u[2]
    pv = half + gw * e_v[0] + gu * e_v[1] + gv * e_v[2]
    grid_inv = torch.stack([pv * norm_scale - 1.0, pu * norm_scale - 1.0, pw * norm_scale - 1.0], dim=-1)[None]

    out_direct = F.grid_sample(rot_direct[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    out_peak = F.grid_sample(rot_peak[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    return out_direct, out_peak, solver_cache, h_std


def infer_segment(vol, reader, umb, polarity, pts_zyx_P3, *, side, step, stride_w, batch_size, tta_mode, sigma_div, device, g1_cache):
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
    print(f"  Active windows: {len(active_wins)} (polarity={polarity}, stride_w={stride_w}, tta={tta_mode}, bs={batch_size})", flush=True)
    tot_dir = np.zeros(P, dtype=np.float64)
    tot_pk = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    half = (side - 1) / 2.0
    norm_scale = 2.0 / (side - 1)
    solver_cache = None
    h_stds = []

    t0 = time.time()
    for wi, (oz, oy, ox, idxs) in enumerate(active_wins):
        crop = read_crop_padded(vol, oz, oy, ox, side)
        ink_dir, ink_pk, solver_cache, h_std = predict_crop_curved(
            crop, oz, oy, ox, umb, polarity, reader, device,
            stride_w=stride_w, batch_size=batch_size, tta_mode=tta_mode,
            g1_cache=g1_cache, solver_cache=solver_cache,
        )
        h_stds.append(h_std)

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
        tot_dir[idxs] += gauss * samp(ink_dir)
        tot_pk[idxs] += gauss * samp(ink_pk)
        weight_P[idxs] += gauss

        if (wi + 1) % 20 == 0 or (wi + 1) == len(active_wins):
            el = time.time() - t0
            rate = (wi + 1) / max(el, 1e-6)
            eta = (len(active_wins) - wi - 1) / max(rate, 1e-6)
            print(f"    win {wi+1}/{len(active_wins)} ({el:.1f}s, {el/(wi+1):.2f}s/win, ETA {eta:.0f}s, h_std={np.mean(h_stds):.2f})", flush=True)

    seen = weight_P > 0
    o_dir = np.full(P, np.nan, dtype=np.float32)
    o_pk = np.full(P, np.nan, dtype=np.float32)
    o_dir[seen] = (tot_dir[seen] / weight_P[seen]).astype(np.float32)
    o_pk[seen] = (tot_pk[seen] / weight_P[seen]).astype(np.float32)
    return o_dir, o_pk, {"windows": len(active_wins), "h_std_mean_vox": round(float(np.mean(h_stds)), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("models/reader-v3/reader-v3.pth"))
    p.add_argument("--umbilicus", type=Path, default=Path("umbilicus_0841/umbilicus_grad_ray.json"))
    p.add_argument("--polarity", type=int, choices=(-1, 1), required=True)
    p.add_argument("--out-dir", type=Path, default=Path("step3_curved"))
    p.add_argument("--points-npz", type=Path, default=Path("bench_0841/points_0841_9um.npz"))
    p.add_argument("--vol9", type=str, default="bench_0841/vol9.zarr/0")
    p.add_argument("--side", type=int, default=256)
    p.add_argument("--step", type=int, default=160)
    p.add_argument("--stride-w", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--tta-mode", choices=tuple(TTA_MODES.keys()), default="rot4")
    p.add_argument("--sigma-div", type=float, default=12.0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    print(f"Step 3 Curved start: gpu={torch.cuda.get_device_name(0)} pci={torch.cuda.get_device_properties(0).pci_bus_id} polarity={args.polarity} stride_w={args.stride_w} tta={args.tta_mode} bs={args.batch_size}", flush=True)

    payload = load_checkpoint_payload(args.checkpoint)
    cm = build_repo_training_model_bundle(payload, args.checkpoint)
    reader = cm.model.to(device).eval()

    vol = zarr.open(args.vol9, mode="r")
    pts_data = np.load(args.points_npz)
    umb = Umbilicus(args.umbilicus)
    g1_cache: dict = {}

    preds_dir_9: dict[str, np.ndarray] = {}
    preds_pk_9: dict[str, np.ndarray] = {}
    preds_dir_wide: dict[str, np.ndarray] = {}
    preds_pk_wide: dict[str, np.ndarray] = {}
    all_stats: dict = {}

    # Index of OFFSETS_9UM (-4..+4) inside OFFSETS_WIDE (-12..+12) is 8..17
    idx9 = [OFFSETS_WIDE.index(o) for o in OFFSETS_9UM]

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
        all_zyx = np.concatenate([(base_xyz + o * base_n)[:, ::-1] for o in OFFSETS_WIDE], axis=0)
        p_dir, p_pk, stats = infer_segment(
            vol, reader, umb, args.polarity, all_zyx,
            side=args.side, step=args.step, stride_w=args.stride_w, batch_size=args.batch_size,
            tta_mode=args.tta_mode, sigma_div=args.sigma_div, device=device, g1_cache=g1_cache,
        )
        all_stats[seg] = stats
        for store_w, store_9, arr in (
            (preds_dir_wide, preds_dir_9, p_dir),
            (preds_pk_wide, preds_pk_9, p_pk),
        ):
            band_w = np.full((len(OFFSETS_WIDE), H, W), np.nan, dtype=np.float32)
            for oi in range(len(OFFSETS_WIDE)):
                band_w[oi, ys, xs] = arr[oi * P : (oi + 1) * P]
            store_w[f"{seg}__band"] = band_w
            store_9[f"{seg}__band"] = band_w[idx9]

    np.savez_compressed(args.out_dir / "step3_curved_gauss_preds.npz", **preds_dir_9)
    np.savez_compressed(args.out_dir / "step3_curved_peak_gauss_preds.npz", **preds_pk_9)
    np.savez_compressed(args.out_dir / "step3_curved_gauss_wide25.npz", **preds_dir_wide)
    np.savez_compressed(args.out_dir / "step3_curved_peak_gauss_wide25.npz", **preds_pk_wide)
    elapsed = time.time() - t_all
    (args.out_dir / "step3_stats.json").write_text(json.dumps({"elapsed_s": round(elapsed, 2), "polarity": args.polarity, "segments": all_stats}, indent=2))
    print(f"Step 3 Curved DONE in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
