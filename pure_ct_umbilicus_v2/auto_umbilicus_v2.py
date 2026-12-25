#!/usr/bin/env python3
"""Deterministic pure-CT umbilicus estimator v2 (frozen parameters).

Input: public CT Zarr only (HTTPS S3 URL or local .zarr directory), level-5 pyramid
(32x downsampled). No mesh, segmentation, or external annotation.

Frozen v2 method (2D Nematic Structure-Tensor Radial Alignment + 3D Viterbi DP):
  - level-5 slice k averaged with neighbours k-1..k+1, sampled every 2 slices (64 full-res vox)
  - foreground mask = binary_fill_holes(mean > 0); Euclidean distance transform dt
  - 2D Structure Tensor (sigma_d=0.8, rho=2.0) -> coherence-weighted normalized nematic field
      Q1 = (Jxx - Jyy) / (Jxx + Jyy + eps), Q2 = (2*Jxy) / (Jxx + Jyy + eps)
    masked to interior (dt >= 3.0)
  - FFT radial-alignment correlation with inner-weighted nematic kernel
      K(r) ~ (r + 2)^(-2) for r in [1.5, 45], combined with gentle interior prior dt_prior=0.10 * (dt/dt_max)^2
  - 3D Viterbi Dynamic Programming along z (stride=2, top_k=64, lam=0.0008) + 5x5 local peak refinement
  - NaN slices linearly interpolated; z-axis robust smoothing (median_k=5, Gaussian sigma=4.0 samples)
  - level index i -> full-res coordinate (i + 0.5) * 32 - 0.5

Output: official umbilicus JSON {"control_points": [{"x","y","z","score"}...], "metadata": {...}}
in full-resolution level-0 voxels, (x, y, z) order.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

FROZEN = {
    "version": "v2",
    "level": 5,
    "scale": 32.0,
    "z_step_level": 2,
    "slab_half": 1,
    "mask_threshold": 0,
    "min_mask_pixels": 40,
    "sigma_d": 0.8,
    "rho": 2.0,
    "border_px": 3.0,
    "kernel_r_max": 45,
    "kernel_r_min": 1.5,
    "kernel_r0": 2.0,
    "kernel_r_power": 2.0,
    "dt_prior": 0.10,
    "dp_stride": 2,
    "dp_top_k": 64,
    "dp_lambda": 0.0008,
    "smooth_median_k": 5,
    "smooth_sigma_samples": 4.0,
    "method": "nematic_structure_tensor_radial_corr_3d_dp",
}


def _get(url: str, retries: int = 6):
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(1 + a)
    raise RuntimeError(f"failed to fetch {url}")


def _read_local(path: Path):
    return path.read_bytes() if path.exists() else None


def load_level(volume: str, level: int = 5, workers: int = 32):
    """Return (volume_level_zyx uint8, full_shape_zyx, level_meta)."""
    remote = volume.startswith("http://") or volume.startswith("https://")
    base = volume.rstrip("/")
    if base.endswith("/0"):
        base = base[:-2]

    def rd(rel):
        if remote:
            return _get(base + "/" + rel)
        return _read_local(Path(base) / rel)

    raw0 = rd("0/.zarray")
    if raw0 is None:
        raise FileNotFoundError(f"missing 0/.zarray under {base}")
    full_shape = list(json.loads(raw0)["shape"])
    rawl = rd(f"{level}/.zarray")
    if rawl is None:
        raise FileNotFoundError(f"missing {level}/.zarray under {base}")
    meta = json.loads(rawl)
    if meta.get("compressor") is not None or meta.get("dtype") != "|u1":
        raise ValueError(f"unsupported zarr encoding: compressor={meta.get('compressor')} dtype={meta.get('dtype')}")
    Z, Y, X = meta["shape"]
    cz, cy, cx = meta["chunks"]
    keys = [(a, b, c) for a in range(-(-Z // cz)) for b in range(-(-Y // cy)) for c in range(-(-X // cx))]
    vol = np.zeros((Z, Y, X), np.uint8)

    def fetch(k):
        return k, rd(f"{level}/{k[0]}/{k[1]}/{k[2]}")

    present = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, raw in ex.map(fetch, keys):
            if raw is None:
                continue
            present += 1
            a = np.frombuffer(raw, np.uint8).reshape(cz, cy, cx)
            z0, y0, x0 = k[0] * cz, k[1] * cy, k[2] * cx
            vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx] = a[: Z - z0, : Y - y0, : X - x0]
    meta["_chunks_present"] = present
    meta["_chunks_total"] = len(keys)
    return vol, full_shape, meta


def l2f(i, s=FROZEN["scale"]):
    return (np.asarray(i, dtype=np.float64) + 0.5) * s - 0.5


def _make_nematic_kernels():
    R = FROZEN["kernel_r_max"]
    r_min = FROZEN["kernel_r_min"]
    r0 = FROZEN["kernel_r0"]
    r_pow = FROZEN["kernel_r_power"]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    r2 = xx * xx + yy * yy
    r = np.sqrt(r2)
    w = np.where((r >= r_min) & (r <= R), 1.0 / ((r + r0) ** r_pow), 0.0).astype(np.float32)
    w = w / (w.sum() + 1e-8)
    inv_r2 = np.where(r2 > 0, 1.0 / np.maximum(r2, 1e-6), 0.0)
    k1 = (w * (xx * xx - yy * yy) * inv_r2).astype(np.float32)
    k2 = (w * (2.0 * xx * yy) * inv_r2).astype(np.float32)
    return k1, k2


def _nematic_score_slice(img: np.ndarray, k1: np.ndarray, k2: np.ndarray):
    mask = ndimage.binary_fill_holes(img > FROZEN["mask_threshold"])
    if int(mask.sum()) < FROZEN["min_mask_pixels"]:
        return None
    dt = ndimage.distance_transform_edt(mask).astype(np.float32)
    sm = ndimage.gaussian_filter(img.astype(np.float32), FROZEN["sigma_d"])
    gy, gx = np.gradient(sm)
    rho = FROZEN["rho"]
    Jxx = ndimage.gaussian_filter(gx * gx, rho)
    Jyy = ndimage.gaussian_filter(gy * gy, rho)
    Jxy = ndimage.gaussian_filter(gx * gy, rho)
    tr = Jxx + Jyy
    border = FROZEN["border_px"]
    inner = (dt >= border).astype(np.float32)
    if float(inner.sum()) < 30.0:
        inner = mask.astype(np.float32)
    tr_med = float(np.median(tr[inner > 0])) + 1e-6
    inv_tr = inner / (tr + 0.05 * tr_med)
    Q1 = (Jxx - Jyy) * inv_tr
    Q2 = (2.0 * Jxy) * inv_tr
    S = signal.fftconvolve(Q1, k1, mode="same") + signal.fftconvolve(Q2, k2, mode="same")
    if FROZEN["dt_prior"] > 0:
        dt_norm = dt / (float(dt.max()) + 1e-6)
        S = S + FROZEN["dt_prior"] * (dt_norm ** 2)
    return np.where(dt >= max(2.0, border * 0.6), S, -1e9).astype(np.float32)


def estimate_track(vol: np.ndarray):
    """Frozen v2 estimator. Returns (k_level, x_level, y_level) in level-5 index units."""
    step = FROZEN["z_step_level"]
    h = FROZEN["slab_half"]
    stride = FROZEN["dp_stride"]
    top_k = FROZEN["dp_top_k"]
    lam = FROZEN["dp_lambda"]

    ks = np.arange(0, vol.shape[0], step)
    k1, k2 = _make_nematic_kernels()

    score_maps = []
    cands = []
    for k in ks:
        img = vol[max(0, k - h):min(vol.shape[0], k + h + 1)].mean(0)
        S = _nematic_score_slice(img, k1, k2)
        score_maps.append(S)
        if S is None:
            cands.append(None)
            continue
        sub = S[::stride, ::stride]
        flat = sub.ravel()
        valid = np.nonzero(flat > -1e8)[0]
        if len(valid) == 0:
            cands.append(None)
            continue
        if len(valid) > top_k:
            top = valid[np.argpartition(flat[valid], -top_k)[-top_k:]]
        else:
            top = valid
        ys = (top // sub.shape[1]) * stride
        xs = (top % sub.shape[1]) * stride
        cands.append((xs.astype(np.float64), ys.astype(np.float64), flat[top].astype(np.float64)))

    valid_idx = [i for i, c in enumerate(cands) if c is not None]
    if not valid_idx:
        raise RuntimeError("no foreground slices found in volume")

    cs = np.full((len(ks), 2), np.nan, dtype=np.float64)
    prev_i = valid_idx[0]
    dp_prev = cands[prev_i][2].copy()
    ptrs = [None] * len(ks)
    for idx in valid_idx[1:]:
        cx, cy, sc = cands[idx]
        px0, py0, _ = cands[prev_i]
        dz = max(1, idx - prev_i)
        dist2 = (cx[:, None] - px0[None, :]) ** 2 + (cy[:, None] - py0[None, :]) ** 2
        tot = dp_prev[None, :] - (lam / dz) * dist2
        bp = np.argmax(tot, axis=1)
        dp_prev = sc + tot[np.arange(len(cx)), bp]
        ptrs[idx] = (prev_i, bp)
        prev_i = idx

    cur = int(np.argmax(dp_prev))
    idx = valid_idx[-1]
    while True:
        cx, cy, _ = cands[idx]
        S = score_maps[idx]
        ix, iy = int(cx[cur]), int(cy[cur])
        H, W = S.shape
        x0, x1 = max(0, ix - 2), min(W, ix + 3)
        y0, y1 = max(0, iy - 2), min(H, iy + 3)
        patch = S[y0:y1, x0:x1]
        py_loc, px_loc = np.unravel_index(np.argmax(patch), patch.shape)
        cs[idx] = [x0 + px_loc, y0 + py_loc]
        if ptrs[idx] is None:
            break
        prev_i, bp = ptrs[idx]
        cur = int(bp[cur])
        idx = prev_i

    ok = ~np.isnan(cs[:, 0])
    xs = np.interp(ks, ks[ok], cs[ok, 0])
    ys = np.interp(ks, ks[ok], cs[ok, 1])
    if FROZEN["smooth_median_k"] > 1:
        xs = ndimage.median_filter(xs, size=FROZEN["smooth_median_k"], mode="nearest")
        ys = ndimage.median_filter(ys, size=FROZEN["smooth_median_k"], mode="nearest")
    if FROZEN["smooth_sigma_samples"] > 0:
        xs = ndimage.gaussian_filter1d(xs, FROZEN["smooth_sigma_samples"], mode="nearest")
        ys = ndimage.gaussian_filter1d(ys, FROZEN["smooth_sigma_samples"], mode="nearest")
    return ks, xs, ys


def track_to_json(ks, xs, ys, volume: str, full_shape, meta: dict) -> dict:
    pts = [
        {
            "x": round(float(l2f(x)), 2),
            "y": round(float(l2f(y)), 2),
            "z": round(float(l2f(k)), 2),
            "score": 1.0,
        }
        for k, x, y in zip(ks, xs, ys)
    ]
    return {
        "control_points": pts,
        "metadata": {
            "total_points": len(pts),
            "source": "auto_umbilicus_v2.py (pure CT, level-5 pyramid, nematic structure-tensor 3D DP)",
            "volume": volume,
            "volume_slices": int(full_shape[0]),
            "volume_height": int(full_shape[1]),
            "volume_width": int(full_shape[2]),
            "level": FROZEN["level"],
            "level_shape_zyx": list(meta["shape"]),
            "frozen_parameters": FROZEN,
            "coordinate_order": "x, y, z in full-resolution level-0 voxels",
        },
    }


def estimate_umbilicus(volume: str) -> dict:
    vol, full_shape, meta = load_level(volume, FROZEN["level"])
    ks, xs, ys = estimate_track(vol)
    return track_to_json(ks, xs, ys, volume, full_shape, meta)


def main():
    p = argparse.ArgumentParser(description="Pure-CT automatic umbilicus v2 (frozen parameters)")
    p.add_argument("--volume", required=True, help="HTTPS S3 Zarr URL or local .zarr directory")
    p.add_argument("--out", required=True, type=Path, help="output umbilicus JSON path")
    p.add_argument("--from-npy", type=Path, default=None, help="optional pre-downloaded level-5 .npy (skips download; needs --full-shape)")
    p.add_argument("--full-shape", type=str, default=None, help="Z,Y,X full-res shape, only with --from-npy")
    a = p.parse_args()
    t = time.time()
    if a.from_npy is not None:
        vol = np.load(a.from_npy)
        full_shape = [int(v) for v in a.full_shape.split(",")]
        meta = {"shape": list(vol.shape)}
        ks, xs, ys = estimate_track(vol)
        d = track_to_json(ks, xs, ys, a.volume, full_shape, meta)
    else:
        d = estimate_umbilicus(a.volume)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=1))
    print(f"wrote {a.out} points={len(d['control_points'])} seconds={time.time() - t:.1f}", flush=True)


if __name__ == "__main__":
    main()
