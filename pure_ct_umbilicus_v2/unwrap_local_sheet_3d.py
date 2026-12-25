#!/usr/bin/env python3
"""3D-Normal Auto-Orienting Pure-CT Single-Sheet Unwrapper (Zero External Mesh). CPU-only.

For each top ink peak the local 3D structure-tensor sheet normal n = (nz, ny, nx) is
estimated from the CT gradients in a +-32 voxel neighbourhood. The normal decides
which single-sheet tracker is used:

  Mode XY  (|nz| >= 0.6): the sheet is close to horizontal (flattened / face-on
           layers). A smooth height field z*(y, x) is integrated with a Viterbi
           tracker and the ink is max-projected over +-3 voxels along z.
  Mode ZS  (|nz| <  0.6): the sheet is close to vertical (scroll wraps). The sheet
           curve is tangent-tracked in (y, x) on the peak slice, then followed
           through z, giving a local (z, s) image of that one sheet; the ink is
           max-projected over +-3 voxels along the in-plane sheet normal.

No external mesh, segmentation or surface volume is used: only the CT volume and
the 3D ink prediction of the run directory.

Examples:
  python unwrap_local_sheet_3d.py --run-dir runs/PHerc0268_roi1024x512 \
      --umbilicus umbilicus_auto/PHerc0268.json --out-dir sheet_unwrapped
  python unwrap_local_sheet_3d.py --smoke-test
"""
import os
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse, json, math, time, urllib3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import zarr
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, median_filter

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
NZ_THRESH = 0.6


def load_font(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def load_umbilicus(sid, umbilicus=None, umbilicus_dir=None, auto_umbilicus_dir=None):
    """Resolve the umbilicus JSON: explicit --umbilicus file, else <sid>.json in
    --umbilicus-dir (official), else <sid>.json in --auto-umbilicus-dir (pure-CT auto)."""
    path, kind = None, None
    if umbilicus is not None:
        path, kind = Path(umbilicus), "explicit"
    elif umbilicus_dir is not None and (Path(umbilicus_dir) / f"{sid}.json").exists():
        path, kind = Path(umbilicus_dir) / f"{sid}.json", "official"
    elif auto_umbilicus_dir is not None and (Path(auto_umbilicus_dir) / f"{sid}.json").exists():
        path, kind = Path(auto_umbilicus_dir) / f"{sid}.json", "auto"
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"No umbilicus JSON for {sid}. Pass --umbilicus FILE, or --umbilicus-dir / "
            f"--auto-umbilicus-dir containing {sid}.json")
    j = json.loads(path.read_text())
    cp = sorted(j["control_points"], key=lambda p: p["z"])
    return (path.name, kind,
            np.array([p["z"] for p in cp], float),
            np.array([p["x"] for p in cp], float),
            np.array([p["y"] for p in cp], float))


def lookup_volume_url(sid, inventory):
    inv = json.loads(Path(inventory).read_text())
    for it in (inv if isinstance(inv, list) else inv.get("scrolls", [])):
        if it.get("id") == sid or it.get("scroll") == sid:
            return f"{S3_BASE}/{it['vol']}"
    raise KeyError(f"{sid} not found in inventory {inventory}")


def fetch_or_load_ct_roi(run_dir, volume_url, z0, y0, x0, nz, ny, nx, workers=16):
    cache_npy = run_dir / "ct_roi_uint8.npy"
    if cache_npy.exists():
        arr = np.asarray(np.load(str(cache_npy), mmap_mode="r"))
        if arr.shape == (nz, ny, nx):
            print(f"[CT] Loaded cached {cache_npy} shape={arr.shape}", flush=True)
            return arr
    t0 = time.time()
    base = volume_url[:-2] if volume_url.endswith("/0") else volume_url
    http = urllib3.PoolManager(num_pools=4, maxsize=64, timeout=urllib3.Timeout(connect=15.0, read=60.0))
    def http_get(url, attempts=6):
        last = None
        for a in range(attempts):
            try:
                r = http.request("GET", url, preload_content=True)
                if r.status == 404:
                    return 404, b""
                if r.status == 200:
                    return 200, r.data
                last = RuntimeError(f"HTTP {r.status}")
            except Exception as e:
                last = e
            time.sleep(min(10.0, 0.5 * (2 ** a)))
        raise RuntimeError(f"GET failed {url}: {last}")
    st, body = http_get(f"{base}/0/.zarray")
    meta = json.loads(body.decode())
    chunks = tuple(int(v) for v in meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    cz_s, cy_s, cx_s = chunks
    expected = int(np.prod(chunks)) * dtype.itemsize
    keys = [(cz, cy, cx)
            for cz in range(z0 // cz_s, (z0 + nz - 1) // cz_s + 1)
            for cy in range(y0 // cy_s, (y0 + ny - 1) // cy_s + 1)
            for cx in range(x0 // cx_s, (x0 + nx - 1) // cx_s + 1)]
    print(f"[CT] Fetching {len(keys)} chunks from S3...", flush=True)
    out = np.zeros((nz, ny, nx), dtype=dtype)
    def fetch_one(key):
        cz, cy, cx = key
        st2, raw = http_get(f"{base}/0/{cz}/{cy}/{cx}")
        if st2 != 200 or len(raw) == 0:
            return key, None
        if len(raw) != expected:
            raise RuntimeError(f"size mismatch {key}")
        return key, np.frombuffer(raw, dtype=dtype).reshape(chunks)
    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(fetch_one, k) for k in keys]):
            (cz, cy, cx), chunk = fut.result()
            if chunk is None:
                continue
            n_ok += 1
            gz0, gy0, gx0 = cz * cz_s, cy * cy_s, cx * cx_s
            oz0, oy0, ox0 = max(gz0, z0), max(gy0, y0), max(gx0, x0)
            oz1 = min(gz0 + cz_s, z0 + nz)
            oy1 = min(gy0 + cy_s, y0 + ny)
            ox1 = min(gx0 + cx_s, x0 + nx)
            out[oz0 - z0:oz1 - z0, oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = chunk[
                oz0 - gz0:oz1 - gz0, oy0 - gy0:oy1 - gy0, ox0 - gx0:ox1 - gx0]
    if out.dtype != np.uint8:
        nzv = out[out > 0]
        lo, hi = (np.percentile(nzv[::16], [0.5, 99.5]) if nzv.size else (0, 1))
        out = np.clip((out.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    tmp = run_dir / "ct_roi_uint8.tmp.npy"
    np.save(str(tmp), out)
    tmp.replace(cache_npy)
    print(f"[CT] Cached {cache_npy} ({n_ok}/{len(keys)}) in {time.time()-t0:.1f}s", flush=True)
    return out


def find_top_ink_peaks(ink, xu, yu, k=6, min_xy_dist=150.0, border=40, min_r=40.0):
    nz, ny, nx = ink.shape
    ds = ink[: (nz // 2) * 2, : (ny // 2) * 2, : (nx // 2) * 2].reshape(
        nz // 2, 2, ny // 2, 2, nx // 2, 2).max(axis=(1, 3, 5)).astype(np.float32)
    sm = gaussian_filter(ds, sigma=(1.5, 1.5, 1.5))
    mx = maximum_filter(sm, size=(9, 15, 15))
    cz, cy, cx = np.where((sm == mx) & (sm > 15.0))
    order = np.argsort(sm[cz, cy, cx])[::-1]
    peaks = []
    for idx in order:
        z_c, y_c, x_c = int(cz[idx]) * 2, int(cy[idx]) * 2, int(cx[idx]) * 2
        if not (border <= y_c < ny - border and border <= x_c < nx - border and 16 <= z_c < nz - 16):
            continue
        r0 = math.hypot(x_c - xu[z_c], y_c - yu[z_c])
        if r0 < min_r:
            continue
        if any(math.hypot(x_c - p["x0"], y_c - p["y0"]) < min_xy_dist for p in peaks):
            continue
        zb0, zb1 = max(0, z_c - 6), min(nz, z_c + 7)
        yb0, yb1 = max(0, y_c - 6), min(ny, y_c + 7)
        xb0, xb1 = max(0, x_c - 6), min(nx, x_c + 7)
        patch = ink[zb0:zb1, yb0:yb1, xb0:xb1]
        rz, ry, rx = np.unravel_index(int(np.argmax(patch)), patch.shape)
        z0_p, y0_p, x0_p = zb0 + int(rz), yb0 + int(ry), xb0 + int(rx)
        peaks.append({
            "rank": len(peaks) + 1, "z0": z0_p, "y0": y0_p, "x0": x0_p,
            "max_ink": int(ink[z0_p, y0_p, x0_p]),
            "cluster_score": float(sm[cz[idx], cy[idx], cx[idx]]),
            "r0": round(math.hypot(x0_p - xu[z0_p], y0_p - yu[z0_p]), 2),
            "theta0_rad": round(math.atan2(y0_p - yu[z0_p], x0_p - xu[z0_p]), 4),
        })
        if len(peaks) >= k:
            break
    return peaks


def estimate_3d_normal(ct_vol, z0, y0, x0, half=32, sigma=2.0):
    nz, ny, nx = ct_vol.shape
    z1, z2 = max(0, z0 - half), min(nz, z0 + half + 1)
    y1, y2 = max(0, y0 - half), min(ny, y0 + half + 1)
    x1, x2 = max(0, x0 - half), min(nx, x0 + half + 1)
    patch = ct_vol[z1:z2, y1:y2, x1:x2].astype(np.float32)
    sm = gaussian_filter(patch, sigma=sigma)
    gz, gy, gx = np.gradient(sm)
    Jzz = float(np.mean(gz * gz)); Jyy = float(np.mean(gy * gy)); Jxx = float(np.mean(gx * gx))
    Jzy = float(np.mean(gz * gy)); Jzx = float(np.mean(gz * gx)); Jyx = float(np.mean(gy * gx))
    J = np.array([[Jzz, Jzy, Jzx], [Jzy, Jyy, Jyx], [Jzx, Jyx, Jxx]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(J)
    n = evecs[:, int(np.argmax(evals))]
    n = n / (np.linalg.norm(n) + 1e-8)
    if n[0] < 0:
        n = -n
    return n.astype(np.float64)


def viterbi_1d(score_2d, max_step=1, lam=0.25, anchor_col=None, anchor_idx=None):
    T, S = score_2d.shape
    if anchor_col is not None and anchor_idx is not None:
        path = np.zeros(T, dtype=np.int32)
        path[anchor_col] = anchor_idx
        if anchor_col < T - 1:
            sub = score_2d[anchor_col:].copy()
            sub[0, :] = -1e9; sub[0, anchor_idx] = score_2d[anchor_col, anchor_idx]
            path[anchor_col:] = viterbi_1d(sub, max_step=max_step, lam=lam)
        if anchor_col > 0:
            sub = score_2d[:anchor_col + 1][::-1].copy()
            sub[0, :] = -1e9; sub[0, anchor_idx] = score_2d[anchor_col, anchor_idx]
            path[:anchor_col + 1] = viterbi_1d(sub, max_step=max_step, lam=lam)[::-1]
        return path
    dp = np.full((T, S), -1e18, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int16)
    dp[0] = score_2d[0]
    for t in range(1, T):
        prev = dp[t - 1]
        best_val = np.full(S, -1e18); best_prev = np.zeros(S, dtype=np.int16)
        for sh in range(-max_step, max_step + 1):
            pen = lam * (sh * sh)
            if sh == 0:
                cand = prev - pen
                m = cand > best_val
                best_val[m] = cand[m]; best_prev[m] = np.arange(S, dtype=np.int16)[m]
            elif sh > 0:
                cand = prev[:-sh] - pen
                m = cand > best_val[sh:]
                idx = np.where(m)[0]
                best_val[idx + sh] = cand[idx]; best_prev[idx + sh] = idx.astype(np.int16)
            else:
                k = -sh
                cand = prev[k:] - pen
                m = cand > best_val[:-k]
                idx = np.where(m)[0]
                best_val[idx] = cand[idx]; best_prev[idx] = (idx + k).astype(np.int16)
        dp[t] = best_val + score_2d[t]
        back[t] = best_prev
    path = np.zeros(T, dtype=np.int32)
    path[T - 1] = int(np.argmax(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path


def compute_ct_sheetness_2d(ct_slice):
    img = ct_slice.astype(np.float32)
    ridge = gaussian_filter(img, 1.2) - gaussian_filter(img, 8.0)
    gy, gx = np.gradient(gaussian_filter(img, 1.2))
    jxx = gaussian_filter(gx * gx, 5.0); jxy = gaussian_filter(gx * gy, 5.0); jyy = gaussian_filter(gy * gy, 5.0)
    ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return ridge, np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def method_a_zs(ct_vol, ink_vol, peak, s_half=300, ds_step=2.0, slab_half=3):
    nz, ny, nx_dim = ink_vol.shape
    z0, y0, x0 = peak["z0"], peak["y0"], peak["x0"]
    ridge_z0, norm_x, norm_y = compute_ct_sheetness_2d(ct_vol[z0])
    ink_z0 = gaussian_filter(ink_vol[z0].astype(np.float32), 1.2)
    r_std = max(float(np.std(ridge_z0)), 1.0)
    score_z0 = ridge_z0 / r_std + 0.20 * (ink_z0 / 60.0)

    def sample_2d(arr, y, x):
        return float(map_coordinates(arr, [[y], [x]], order=1, mode="nearest")[0])

    nx0 = sample_2d(norm_x, y0, x0); ny0 = sample_2d(norm_y, y0, x0)
    nlen = math.hypot(nx0, ny0)
    nx0, ny0 = (nx0 / nlen, ny0 / nlen) if nlen > 1e-6 else (1.0, 0.0)
    d_grid = np.linspace(-4.0, 4.0, 17)
    vals_s = map_coordinates(score_z0, [y0 + d_grid * ny0, x0 + d_grid * nx0], order=1, mode="nearest") - 0.02 * (d_grid ** 2)
    d_best = float(d_grid[int(np.argmax(vals_s))])
    xs_seed, ys_seed = x0 + d_best * nx0, y0 + d_best * ny0
    n_steps = int(round(s_half / ds_step))

    def trace_dir(sign):
        pts = []; cx, cy, pnx, pny = xs_seed, ys_seed, nx0, ny0
        for _ in range(n_steps):
            tx, ty = sign * (-pny), sign * pnx
            px, py = cx + ds_step * tx, cy + ds_step * ty
            if 4 <= px < nx_dim - 4 and 4 <= py < ny - 4:
                lnx = sample_2d(norm_x, py, px); lny = sample_2d(norm_y, py, px)
                ll = math.hypot(lnx, lny)
                if ll > 1e-6:
                    lnx, lny = lnx / ll, lny / ll
                    if lnx * pnx + lny * pny < 0:
                        lnx, lny = -lnx, -lny
                    lnx, lny = 0.65 * pnx + 0.35 * lnx, 0.65 * pny + 0.35 * lny
                    ll2 = math.hypot(lnx, lny); lnx, lny = lnx / ll2, lny / ll2
                else:
                    lnx, lny = pnx, pny
                dg = np.linspace(-3.0, 3.0, 13)
                sc = map_coordinates(score_z0, [py + dg * lny, px + dg * lnx], order=1, mode="nearest") - 0.04 * (dg ** 2)
                db = float(dg[int(np.argmax(sc))])
                cx, cy = px + db * lnx, py + db * lny
                pnx, pny = lnx, lny
            else:
                cx, cy = px, py
            pts.append((cx, cy))
        return pts

    pts_pos = trace_dir(+1.0); pts_neg = trace_dir(-1.0)
    arr_pts = np.array(pts_neg[::-1] + [(xs_seed, ys_seed)] + pts_pos, float)
    arr_pts[:, 0] = gaussian_filter(arr_pts[:, 0], 1.5)
    arr_pts[:, 1] = gaussian_filter(arr_pts[:, 1], 1.5)
    W = 2 * s_half
    t_old = np.linspace(0, 1, len(arr_pts)); t_new = np.linspace(0, 1, W)
    cx_s = np.interp(t_new, t_old, arr_pts[:, 0]); cy_s = np.interp(t_new, t_old, arr_pts[:, 1])
    dx_s, dy_s = np.gradient(cx_s), np.gradient(cy_s)
    tl = np.hypot(dx_s, dy_s) + 1e-8
    nx_s, ny_s = dy_s / tl, -dx_s / tl
    if nx_s[s_half] * nx0 + ny_s[s_half] * ny0 < 0:
        nx_s, ny_s = -nx_s, -ny_s

    s_idx_c = np.arange(0, W, 2); W_c = len(s_idx_c)
    D_MAX = 32; d_vals = np.arange(-D_MAX, D_MAX + 1, dtype=np.float32); ND = len(d_vals)
    xc_base = cx_s[s_idx_c][:, None] + nx_s[s_idx_c][:, None] * d_vals[None, :]
    yc_base = cy_s[s_idx_c][:, None] + ny_s[s_idx_c][:, None] * d_vals[None, :]
    in_b = (xc_base >= 2) & (xc_base < nx_dim - 2) & (yc_base >= 2) & (yc_base < ny - 2)
    d_path_c = np.zeros((nz, W_c), np.float32)

    def slice_score(z):
        ct_s = map_coordinates(ct_vol[z].astype(np.float32), [yc_base, xc_base], order=1, mode="constant", cval=0.0)
        ink_s = map_coordinates(ink_vol[z].astype(np.float32), [yc_base, xc_base], order=1, mode="constant", cval=0.0)
        ridge = gaussian_filter(ct_s, (1.0, 1.0)) - gaussian_filter(ct_s, (1.0, 7.0))
        sc = ridge / max(float(np.std(ridge)), 1.0) + 0.20 * (ink_s / 60.0)
        sc[~in_b] = -5.0
        return sc.astype(np.float32)

    sc0 = slice_score(z0); sc0 -= 0.03 * (d_vals[None, :] ** 2)
    p0 = viterbi_1d(sc0, max_step=1, lam=0.35, anchor_col=W_c // 2, anchor_idx=D_MAX)
    d_path_c[z0] = p0 - D_MAX
    for direction in (+1, -1):
        prev = p0.copy()
        for z in (range(z0 + 1, nz) if direction == 1 else range(z0 - 1, -1, -1)):
            sc = slice_score(z)
            diff = np.arange(ND)[None, :] - prev[:, None]
            sc[np.abs(diff) > 1] = -1e4; sc -= 0.25 * (diff ** 2)
            cur = viterbi_1d(sc, max_step=1, lam=0.45)
            d_path_c[z] = cur - D_MAX; prev = cur
    d_path_c = gaussian_filter(d_path_c, (1.2, 1.5))
    d_full = np.empty((nz, W), np.float32)
    for z in range(nz):
        d_full[z] = np.interp(np.arange(W), s_idx_c, d_path_c[z])

    ink_mip = np.zeros((nz, W), np.float32)
    ct_flat = np.zeros((nz, W), np.float32)
    valid = np.zeros((nz, W), bool)
    offs = np.arange(-slab_half, slab_half + 1, dtype=np.float32)
    for z in range(nz):
        xs = cx_s + d_full[z] * nx_s; ys = cy_s + d_full[z] * ny_s
        vld = (xs >= 2) & (xs < nx_dim - 2) & (ys >= 2) & (ys < ny - 2)
        valid[z] = vld
        ct_flat[z] = map_coordinates(ct_vol[z].astype(np.float32), [ys, xs], order=1, mode="constant", cval=0.0)
        best = np.zeros(W, np.float32)
        for off in offs:
            best = np.maximum(best, map_coordinates(
                ink_vol[z].astype(np.float32), [ys + off * ny_s, xs + off * nx_s],
                order=1, mode="constant", cval=0.0))
        ink_mip[z] = best * vld
    return {"ink_mip": ink_mip, "ct_flat": ct_flat, "valid": valid, "mode": "ZS"}


def method_xy_zstar(ct_vol, ink_vol, peak, half=256, slab_half=3, z_band=40):
    """Mode XY: fast vectorized z*(y,x) single-sheet tracker + +-3 MIP."""
    NZ, NY, NX = ink_vol.shape
    z0, y0, x0 = peak["z0"], peak["y0"], peak["x0"]
    y_lo = max(2, y0 - half); y_hi = min(NY - 2, y0 + half)
    x_lo = max(2, x0 - half); x_hi = min(NX - 2, x0 + half)
    # Ensure at least 192x192 if possible
    if y_hi - y_lo < 192:
        mid = (y_lo + y_hi) // 2
        y_lo = max(2, mid - 96); y_hi = min(NY - 2, mid + 96)
    if x_hi - x_lo < 192:
        mid = (x_lo + x_hi) // 2
        x_lo = max(2, mid - 96); x_hi = min(NX - 2, mid + 96)
    H, W = y_hi - y_lo, x_hi - x_lo

    z_i0 = max(2, z0 - z_band)
    z_i1 = min(NZ - 2, z0 + z_band + 1)
    ct_sub = ct_vol[z_i0:z_i1, y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    ink_sub = ink_vol[z_i0:z_i1, y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    ct_c = ct_sub[:, ::2, ::2]
    ink_c = ink_sub[:, ::2, ::2]
    Nz, Hc, Wc = ct_c.shape
    seed_z = int(z0 - z_i0)
    yc0 = min(Hc - 1, half // 2)
    xc0 = min(Wc - 1, half // 2)

    ridge = gaussian_filter(ct_c, (1.5, 1.0, 1.0)) - gaussian_filter(ct_c, (8.0, 1.0, 1.0))
    score = ridge / max(float(np.std(ridge)), 1.0) + 0.15 * (ink_c / 60.0)
    zz = np.arange(Nz, dtype=np.float32)

    win_lo, win_hi = max(0, seed_z - 6), min(Nz, seed_z + 7)
    seed_z = win_lo + int(np.argmax(score[win_lo:win_hi, yc0, xc0]))

    z_idx = np.zeros((Hc, Wc), dtype=np.float32)
    sc_row = score[:, yc0, :].T - 0.02 * ((zz[None, :] - seed_z) ** 2)
    p_row = viterbi_1d(sc_row, max_step=1, lam=0.35, anchor_col=xc0, anchor_idx=seed_z)
    z_idx[yc0] = p_row
    for direction in (+1, -1):
        prev = p_row.copy()
        for yi in (range(yc0 + 1, Hc) if direction == 1 else range(yc0 - 1, -1, -1)):
            sc = score[:, yi, :].T.copy()
            diff = zz[None, :] - prev[:, None]
            sc[np.abs(diff) > 1] = -1e4
            sc -= 0.25 * (diff ** 2)
            cur = viterbi_1d(sc, max_step=1, lam=0.45)
            z_idx[yi] = cur
            prev = cur
    z_idx = gaussian_filter(z_idx, 1.2)

    yy = np.broadcast_to((np.arange(H, dtype=np.float32)[:, None]) / 2.0, (H, W))
    xx = np.broadcast_to((np.arange(W, dtype=np.float32)[None, :]) / 2.0, (H, W))
    z_star_local = map_coordinates(z_idx, [yy, xx], order=1, mode="nearest")

    zi = np.clip(np.rint(z_star_local).astype(np.int32), 0, Nz - 1)
    yi = np.arange(H)[:, None]
    xi = np.arange(W)[None, :]
    ct_flat = ct_sub[zi, yi, xi]
    best = ink_sub[zi, yi, xi].copy()
    for off in range(-slab_half, slab_half + 1):
        if off == 0:
            continue
        zo = np.clip(zi + off, 0, Nz - 1)
        best = np.maximum(best, ink_sub[zo, yi, xi])
    valid = (z_star_local >= 0.5) & (z_star_local < Nz - 0.5)
    ink_mip = best * valid
    return {
        "ink_mip": ink_mip.astype(np.float32),
        "ct_flat": ct_flat.astype(np.float32),
        "valid": valid,
        "mode": "XY",
        "z_star_mean": float(z_i0 + np.mean(z_star_local[valid])) if valid.any() else float(z0),
        "patch_yx": [int(y_lo), int(y_hi), int(x_lo), int(x_hi)],
        "patch_size": [int(H), int(W)],
    }


def stretch_u8(img, valid, lo_p=2.0, hi_p=99.8):
    vals = img[valid]
    if vals.size == 0:
        return np.zeros(img.shape, np.uint8)
    lo, hi = np.percentile(vals, [lo_p, hi_p])
    if hi <= lo + 1e-5:
        hi = lo + 1.0
    out = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)
    out[~valid] = 0
    return (out * 255).astype(np.uint8)


def enhance_u8(img, valid):
    den = median_filter(img.astype(np.float32), size=3)
    blur = gaussian_filter(den, 2.5)
    sharp = den + 0.6 * (den - blur)
    bg = gaussian_filter(sharp, 45.0)
    return stretch_u8(sharp - 0.5 * bg, valid, 5.0, 99.7)


def save_peak_panel(out_path, sid, mode, peak, res, vox_um, n_vec):
    ink_mip, ct_flat, valid = res["ink_mip"], res["ct_flat"], res["valid"]
    H, W = ink_mip.shape
    p_raw = stretch_u8(ink_mip, valid)
    p_enh = enhance_u8(ink_mip, valid)
    p_ct = stretch_u8(ct_flat, valid, 1.0, 99.0)
    pad, hdr = 12, 56
    canvas = Image.new("RGB", (W * 3 + pad * 4, H + hdr + pad), (18, 18, 22))
    canvas.paste(Image.fromarray(p_raw).convert("RGB"), (pad, hdr))
    canvas.paste(Image.fromarray(p_enh).convert("RGB"), (pad * 2 + W, hdr))
    canvas.paste(Image.fromarray(p_ct).convert("RGB"), (pad * 3 + W * 2, hdr))
    draw = ImageDraw.Draw(canvas)
    f_hdr, f_sub = load_font(14), load_font(12)
    title = (f"{sid} | Mode {mode} | Peak #{peak['rank']} "
             f"(z={peak['z0']},y={peak['y0']},x={peak['x0']}, max={peak['max_ink']}) "
             f"| n=({n_vec[0]:.2f},{n_vec[1]:.2f},{n_vec[2]:.2f}) "
             f"| {H*vox_um/1000:.2f}x{W*vox_um/1000:.2f}mm | pure-CT +-3vox MIP")
    draw.text((pad, 4), title, fill=(240, 240, 240), font=f_hdr)
    draw.text((pad, 28), "1) Contrast-Stretched Ink MIP", fill=(160, 220, 255), font=f_sub)
    draw.text((pad * 2 + W, 28), "2) Denoised + Sharpened Ink MIP", fill=(160, 255, 180), font=f_sub)
    draw.text((pad * 3 + W * 2, 28), "3) Tracked Single-Sheet CT (d=0)", fill=(255, 210, 150), font=f_sub)
    mm_px = int(round(1000.0 / vox_um))
    for ox in [pad + 14, pad * 2 + W + 14]:
        draw.rectangle([ox, hdr + H - 20, ox + mm_px, hdr + H - 15], fill=(255, 230, 80))
        draw.text((ox, hdr + H - 36), f"1.0 mm ({mm_px} vox)", fill=(255, 230, 80), font=f_sub)
    canvas.save(str(out_path))


def save_overview(out_path, sid, mode_counts, peaks, results, vox_um):
    tw = 420
    panels = []
    for pk, res in zip(peaks, results):
        enh = enhance_u8(res["ink_mip"], res["valid"])
        H, W = enh.shape
        th = max(1, int(round(tw * H / W)))
        im = Image.fromarray(enh).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        panels.append((pk, res, im, th))
    max_h = max(p[3] for p in panels)
    cols, rows = 3, 2
    pad, hdr = 12, 48
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (max_h + 28) + hdr + pad), (15, 15, 18))
    draw = ImageDraw.Draw(canvas)
    f_hdr, f_sub = load_font(16), load_font(12)
    draw.text((pad, 10),
              f"{sid} — 3D Auto-Orient Single-Sheet Unwraps (Mode XY={mode_counts.get('XY',0)}, "
              f"ZS={mode_counts.get('ZS',0)}) — Pure CT, Zero Mesh",
              fill=(245, 245, 245), font=f_hdr)
    for idx, (pk, res, im, th) in enumerate(panels):
        r_i, c_i = divmod(idx, cols)
        x = pad + c_i * (tw + pad)
        y = hdr + r_i * (max_h + 28)
        canvas.paste(im, (x, y + 20))
        va = res["ink_mip"][res["valid"]]
        p99 = float(np.percentile(va, 99)) if va.size else 0.0
        draw.text((x, y + 2),
                  f"P{pk['rank']} {res['mode']} (z={pk['z0']},y={pk['y0']},x={pk['x0']}) "
                  f"max={pk['max_ink']} p99={p99:.1f}",
                  fill=(180, 240, 200), font=f_sub)
    canvas.save(str(out_path))


def save_xy_diag(out_path, sid, ct_vol, ink_vol, xu, yu, peaks, modes, normals):
    z_mid = ct_vol.shape[0] // 2
    ct_m = stretch_u8(ct_vol[z_mid], np.ones_like(ct_vol[z_mid], bool), 1.0, 99.5)
    rgb = np.stack([ct_m, ct_m, ct_m], -1)
    hi = ink_vol[z_mid] >= 65
    rgb[hi, 0] = np.maximum(rgb[hi, 0], 240)
    rgb[hi, 1] = np.minimum(rgb[hi, 1], 110)
    rgb[hi, 2] = np.minimum(rgb[hi, 2], 40)
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    f = load_font(14)
    ux, uy = float(xu[z_mid]), float(yu[z_mid])
    draw.line([(ux - 14, uy), (ux + 14, uy)], fill=(255, 255, 0), width=2)
    draw.line([(ux, uy - 14), (ux, uy + 14)], fill=(255, 255, 0), width=2)
    for pk, mode, n in zip(peaks, modes, normals):
        color = (0, 230, 255) if mode == "ZS" else (255, 100, 255)
        px, py = pk["x0"], pk["y0"]
        draw.ellipse([px - 8, py - 8, px + 8, py + 8], outline=color, width=2)
        draw.text((px + 10, py - 8), f"P{pk['rank']}{mode} n_z={n[0]:.2f}", fill=color, font=f)
    draw.rectangle([10, 10, 700, 42], fill=(0, 0, 0))
    draw.text((16, 16),
              f"{sid} XY z={z_mid} | Yellow+=Umb | Red=Ink>=65 | Cyan=ZS | Magenta=XY",
              fill=(255, 255, 255), font=f)
    im.save(str(out_path))


def process_run(run_dir, out_dir, volume_url=None, top_k=6, file_prefix=None,
                umbilicus=None, umbilicus_dir=None, auto_umbilicus_dir=None,
                inventory=None, scroll_id=None):
    t_all = time.time()
    sid = scroll_id or run_dir.name.split("_")[0]
    prefix = file_prefix or sid
    zp = run_dir / "shard_0_of_1" / "ink3d_uint8.zarr"
    za = zarr.open(str(zp), mode="r")
    ink = np.asarray(za)
    attrs = dict(za.attrs)
    nz, ny, nx = ink.shape
    z0, y0, x0 = int(attrs["z_min"]), int(attrs["y_min"]), int(attrs["x_min"])
    vox_um = float(attrs.get("voxel_um", 8.64))
    print(f"[{sid}] ink shape={ink.shape} max={int(ink.max())} p99.9={float(np.percentile(ink,99.9)):.2f} "
          f"nonzero={int(np.count_nonzero(ink))} vox_um={vox_um}", flush=True)

    upath, ukind, uz, ux_g, uy_g = load_umbilicus(sid, umbilicus, umbilicus_dir, auto_umbilicus_dir)
    zg = z0 + np.arange(nz)
    xu = np.interp(zg, uz, ux_g) - x0
    yu = np.interp(zg, uz, uy_g) - y0
    if volume_url is None and not (run_dir / "ct_roi_uint8.npy").exists():
        if inventory is None:
            raise SystemExit("CT ROI cache ct_roi_uint8.npy not found in --run-dir; pass --volume-url "
                             "(public zarr URL) or --inventory JSON to locate the CT volume.")
        volume_url = lookup_volume_url(sid, inventory)
    if volume_url is None:
        volume_url = ""  # cached CT ROI is used; URL is never requested
    ct = fetch_or_load_ct_roi(run_dir, volume_url, z0, y0, x0, nz, ny, nx)

    peaks = find_top_ink_peaks(ink, xu, yu, k=top_k)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, modes, normals = [], [], []
    mode_counts = {"XY": 0, "ZS": 0}

    for pk in peaks:
        n = estimate_3d_normal(ct, pk["z0"], pk["y0"], pk["x0"], half=32, sigma=2.0)
        mode = "XY" if abs(n[0]) >= NZ_THRESH else "ZS"
        print(f"[{sid}] Peak #{pk['rank']} n=({n[0]:.3f},{n[1]:.3f},{n[2]:.3f}) -> Mode {mode}", flush=True)
        t1 = time.time()
        if mode == "XY":
            half = min(256, pk["y0"] - 2, ny - 2 - pk["y0"], pk["x0"] - 2, nx - 2 - pk["x0"])
            half = max(half, 128)
            res = method_xy_zstar(ct, ink, pk, half=half, slab_half=3, z_band=40)
        else:
            res = method_a_zs(ct, ink, pk, s_half=300, ds_step=2.0, slab_half=3)
        mode_counts[mode] += 1
        modes.append(mode); normals.append(n); results.append(res)
        pk["mode"] = mode
        pk["normal"] = [round(float(v), 4) for v in n]
        va = res["ink_mip"][res["valid"]]
        pk["stats"] = {
            "shape": list(res["ink_mip"].shape),
            "valid_frac": round(float(res["valid"].mean()), 4),
            "mip_max": round(float(va.max()), 1) if va.size else 0.0,
            "mip_p99": round(float(np.percentile(va, 99)), 1) if va.size else 0.0,
        }
        tag = f"mode{mode}"
        save_peak_panel(out_dir / f"{prefix}_{tag}_peak{pk['rank']}.png",
                        sid, mode, pk, res, vox_um, n)
        print(f"[{sid}] Peak #{pk['rank']} Mode {mode} done in {time.time()-t1:.1f}s "
              f"shape={res['ink_mip'].shape} max={pk['stats']['mip_max']} p99={pk['stats']['mip_p99']}", flush=True)

    save_overview(out_dir / f"{prefix}_mode3d_overview.png", sid, mode_counts, peaks, results, vox_um)
    save_xy_diag(out_dir / f"{prefix}_mode3d_xy_diagnostics.png", sid, ct, ink, xu, yu, peaks, modes, normals)
    summary = {
        "scroll_id": sid, "run_dir": str(run_dir), "shape": list(ink.shape),
        "voxel_um": vox_um, "mode_counts": mode_counts, "nz_thresh": NZ_THRESH,
        "peaks": peaks, "elapsed_s": round(time.time() - t_all, 1),
        "umbilicus": upath, "umbilicus_kind": ukind,
    }
    (out_dir / f"{prefix}_mode3d_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{sid}] ALL DONE in {time.time()-t_all:.1f}s modes={mode_counts} -> {out_dir}", flush=True)
    return summary


def _write_synth_zarr(path, arr):
    z = zarr.open(str(path), mode="w", shape=arr.shape, dtype="uint8", chunks=tuple(min(c, 64) for c in arr.shape))
    z[:] = arr
    return z


def make_synthetic_run(root, kind, seed=0):
    """Write a synthetic run directory (ink zarr + cached CT ROI + umbilicus JSON).

    kind == "vertical":   concentric vertical cylindrical wraps -> sheet normal in the XY plane (|nz| ~ 0) -> Mode ZS.
    kind == "horizontal": stacked near-horizontal sheets        -> sheet normal along Z        (|nz| ~ 1) -> Mode XY.
    """
    rng = np.random.default_rng(seed)
    Z, Y, X = 64, 192, 192
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X].astype(np.float32)
    ct = 60.0 + rng.normal(0, 4.0, (Z, Y, X)).astype(np.float32)
    ink = np.zeros((Z, Y, X), np.float32)
    if kind == "vertical":
        r = np.hypot(yy - 96.0, xx - 96.0)
        phase = np.mod(r, 14.0) - 7.0
        ct += 70.0 * np.exp(-(phase ** 2) / (2 * 1.8 ** 2))
        on_sheet = np.exp(-((r - 96.0 + 14.0 * 3) ** 2) / (2 * 2.0 ** 2))  # one wrap at r ~ 54
        blob = np.exp(-(((zz - 32) / 9.0) ** 2 + ((yy - 96) / 16.0) ** 2 + ((xx - 42) / 16.0) ** 2))
        ink = 110.0 * on_sheet * blob
    else:
        zsheet = 32.0 + 0.06 * (yy - 96.0) - 0.03 * (xx - 96.0)
        for k in (-2, -1, 0, 1, 2):
            ct += 70.0 * np.exp(-((zz - zsheet - 14.0 * k) ** 2) / (2 * 1.8 ** 2))
        on_sheet = np.exp(-((zz - zsheet) ** 2) / (2 * 2.0 ** 2))
        blob = np.exp(-(((yy - 50) / 18.0) ** 2 + ((xx - 140) / 18.0) ** 2))
        ink = 110.0 * on_sheet * blob
    ct = np.clip(ct, 0, 255).astype(np.uint8)
    ink = np.clip(ink, 0, 255).astype(np.uint8)
    run = root / f"SYNTH_{kind}_roi"
    (run / "shard_0_of_1").mkdir(parents=True)
    z = _write_synth_zarr(run / "shard_0_of_1" / "ink3d_uint8.zarr", ink)
    z.attrs.update({"z_min": 1000, "y_min": 500, "x_min": 700, "voxel_um": 9.0})
    np.save(str(run / "ct_roi_uint8.npy"), ct)
    umb = root / f"SYNTH_{kind}_umbilicus.json"
    umb.write_text(json.dumps({"control_points": [
        {"z": zg, "x": 700.0 + 96.0, "y": 500.0 + 96.0} for zg in range(900, 1200, 20)]}))
    return run, umb


def smoke_test():
    """CPU-only self-test on synthetic volumes; no network or external data needed."""
    import tempfile
    t0 = time.time()
    expect = {"vertical": "ZS", "horizontal": "XY"}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for kind, want in expect.items():
            run, umb = make_synthetic_run(root, kind)
            out = root / f"out_{kind}"
            summ = process_run(run, out, top_k=1, umbilicus=umb)
            assert summ["peaks"], f"{kind}: no ink peak found"
            got = summ["peaks"][0]["mode"]
            n = summ["peaks"][0]["normal"]
            pngs = sorted(p.name for p in out.glob("*.png"))
            assert got == want, f"{kind}: expected Mode {want}, got {got} (n={n})"
            assert any(f"_mode{want}_peak1.png" in p for p in pngs), f"{kind}: peak panel missing: {pngs}"
            assert (out / f"{run.name.split('_')[0]}_mode3d_summary.json").is_file()
            for p in out.glob("*.png"):
                assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            print(f"[SMOKE OK] synthetic {kind} sheets: n={n} -> Mode {got} (expected {want}); "
                  f"{len(pngs)} PNG panels written", flush=True)
    print(f"SMOKE_TEST_PASS ({time.time() - t0:.1f}s CPU)", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="3D-normal auto-orienting pure-CT single-sheet unwrapper (zero external mesh, CPU-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--run-dir", type=Path,
                    help="Inference run directory containing shard_0_of_1/ink3d_uint8.zarr "
                         "(and optionally the cached CT ROI ct_roi_uint8.npy). The scroll id is the "
                         "part of the directory name before the first underscore.")
    ap.add_argument("--out-dir", type=Path, help="Directory for PNG panels and the summary JSON.")
    ap.add_argument("--umbilicus", type=Path, default=None,
                    help="Umbilicus JSON with control_points [{z, x, y}, ...] in full-volume voxels.")
    ap.add_argument("--umbilicus-dir", type=Path, default=None,
                    help="Directory of official umbilicus JSONs named <scroll_id>.json.")
    ap.add_argument("--auto-umbilicus-dir", type=Path, default=None,
                    help="Directory of pure-CT automatic umbilicus JSONs named <scroll_id>.json "
                         "(used when no official file is found).")
    ap.add_argument("--volume-url", default=None,
                    help="Public CT zarr URL (or local zarr path base) used only if "
                         "<run-dir>/ct_roi_uint8.npy is absent.")
    ap.add_argument("--inventory", type=Path, default=None,
                    help="Optional JSON inventory mapping scroll ids to volume paths, used only if "
                         "neither the CT cache nor --volume-url is given.")
    ap.add_argument("--scroll-id", default=None, help="Override the scroll id inferred from --run-dir.")
    ap.add_argument("--top-k", type=int, default=6, help="Number of ink peaks to unwrap.")
    ap.add_argument("--file-prefix", default=None, help="Output filename prefix (default: scroll id).")
    ap.add_argument("--smoke-test", action="store_true",
                    help="Run the synthetic CPU self-test (both Mode XY and Mode ZS) and exit.")
    args = ap.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if args.run_dir is None or args.out_dir is None:
        ap.error("--run-dir and --out-dir are required (or use --smoke-test)")
    process_run(args.run_dir, args.out_dir, args.volume_url, args.top_k, args.file_prefix,
                umbilicus=args.umbilicus, umbilicus_dir=args.umbilicus_dir,
                auto_umbilicus_dir=args.auto_umbilicus_dir, inventory=args.inventory,
                scroll_id=args.scroll_id)


if __name__ == "__main__":
    main()
