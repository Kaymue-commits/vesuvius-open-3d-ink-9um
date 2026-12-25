#!/usr/bin/env python
"""Zero-mesh cylindrical / radial-shell unwrapper for 3D ink predictions.

Uses ONLY each scroll's umbilicus (x_u(z), y_u(z)) and its 3D uint8 ink prediction
volume. No mesh, no segmentation. Resamples the ROI into (z, theta, r), splits r
into overlapping thin shells (thickness 8, stride 4), takes the max over r inside
each shell -> flat (z, theta) strips, ranks shells, renders inspection PNGs.

CPU only (scipy.ndimage.map_coordinates), so it does not occupy any GPU.
"""
import json, os, glob, time, argparse
import numpy as np
import zarr
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
# Defaults are relative to this file; override with --runs-dir / --umbilicus-dir / --auto-umbilicus-dir.
BASE = HERE
RUNS = os.path.join(HERE, "runs")
UMB_OFFICIAL_DIR = os.path.join(HERE, "umbilicus")
UMB_AUTO_DIR = os.path.join(HERE, "umbilicus_auto")
SINGLE = None  # set in main() for single-volume mode: {"zarr":..., "umbilicus":..., "scroll":...}
NAMES = ["PHerc0826_roi512", "PHerc1545_roi384", "PHerc0800_roi384", "PHerc0125_roi512",
         "PHerc0813_roi512", "PHerc0211_roi512", "PHerc0358_roi512", "PHerc1203_roi512",
         "PHerc0191_roi512", "PHerc0257_roi512", "PHerc0268_roi512", "PHerc1218_roi512",
         "PHerc1447_roi512"]
SHELL_DR = 8
SHELL_STRIDE = 4
R_SKIP = 20.0
MIN_VALID_FRAC = 0.5


def font(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def load_umbilicus(sid):
    if SINGLE is not None:
        path, kind = SINGLE["umbilicus"], "explicit"
        j = json.load(open(path))
        cp = sorted(j["control_points"], key=lambda p: p["z"])
        z = np.array([p["z"] for p in cp], float)
        x = np.array([p["x"] for p in cp], float)
        y = np.array([p["y"] for p in cp], float)
        return path, kind, z, x, y
    off = os.path.join(UMB_OFFICIAL_DIR, f"{sid}.json")
    auto = os.path.join(UMB_AUTO_DIR, f"{sid}.json")
    if os.path.exists(off):
        path, kind = off, "official"
    elif os.path.exists(auto):
        path, kind = auto, "auto_pure_ct"
    else:
        raise FileNotFoundError(sid)
    j = json.load(open(path))
    cp = sorted(j["control_points"], key=lambda p: p["z"])
    z = np.array([p["z"] for p in cp], float)
    x = np.array([p["x"] for p in cp], float)
    y = np.array([p["y"] for p in cp], float)
    return path, kind, z, x, y


def stretch(img, valid, lo_p, hi_p):
    vals = img[valid]
    if vals.size == 0:
        return np.zeros(img.shape, np.uint8)
    lo, hi = np.percentile(vals, lo_p), np.percentile(vals, hi_p)
    if hi <= lo:
        hi = lo + 1
    out = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)
    out[~valid] = 0
    return (out * 255).astype(np.uint8)


def raw_scale(img, vmax, valid):
    out = np.clip(img.astype(np.float32) / max(vmax, 1), 0, 1)
    out[~valid] = 0
    return (out * 255).astype(np.uint8)


def process(name, outdir):
    t0 = time.time()
    d = os.path.join(RUNS, name)
    sid = name.split("_")[0]
    if SINGLE is not None:
        sid = SINGLE["scroll"]
        zp = SINGLE["zarr"]
    else:
        zp = sorted(glob.glob(d + "/shard_*/ink3d_uint8.zarr"))[0]
    za = zarr.open(zp, mode="r")
    vol = np.asarray(za[:]).astype(np.float32)
    at = dict(za.attrs)
    z0, y0, x0 = at["z_min"], at["y_min"], at["x_min"]
    vox_um = float(at.get("voxel_um", 9.362))
    NZ, NY, NX = vol.shape
    upath, ukind, uz, ux, uy = load_umbilicus(sid)

    zg = z0 + np.arange(NZ)
    xu = np.interp(zg, uz, ux) - x0  # local coords
    yu = np.interp(zg, uz, uy) - y0

    # radial range covered by ROI around umbilicus
    corners = np.array([[0, 0], [0, NX - 1], [NY - 1, 0], [NY - 1, NX - 1]], float)  # (y,x)
    rmax = 0.0
    rmin = np.inf
    inside_any = False
    for i in range(NZ):
        cy, cx = yu[i], xu[i]
        dc = np.hypot(corners[:, 0] - cy, corners[:, 1] - cx)
        rmax = max(rmax, dc.max())
        inside = (0 <= cy <= NY - 1) and (0 <= cx <= NX - 1)
        if inside:
            inside_any = True
            rmin = 0.0
        else:
            dyy = max(0 - cy, cy - (NY - 1), 0)
            dxx = max(0 - cx, cx - (NX - 1), 0)
            rmin = min(rmin, np.hypot(dyy, dxx))
    r_lo = max(R_SKIP, np.floor(rmin))
    r_hi = np.ceil(rmax)
    rs = np.arange(r_lo, r_hi + 1, 1.0)
    r_mid = 0.5 * (r_lo + r_hi)
    dth = 1.0 / max(r_mid, 50.0)

    # angular coverage: sample full circle, validity mask removes outside-ROI samples
    ths = np.arange(0, 2 * np.pi, dth)
    NT = len(ths)
    cos_t, sin_t = np.cos(ths), np.sin(ths)

    cyl = np.zeros((NZ, NT, len(rs)), np.float32)
    vld = np.zeros((NZ, NT, len(rs)), bool)
    RR = rs[None, :]
    for i in range(NZ):
        yy = yu[i] + RR * sin_t[:, None]
        xx = xu[i] + RR * cos_t[:, None]
        ok = (yy >= 0) & (yy <= NY - 1) & (xx >= 0) & (xx <= NX - 1)
        zz = np.full(yy.shape, i, np.float32)
        s = map_coordinates(vol, [zz.ravel(), yy.ravel(), xx.ravel()], order=1, mode="constant", cval=0.0)
        cyl[i] = s.reshape(yy.shape)
        vld[i] = ok

    # restrict theta to columns that have any valid sample (crop angular span)
    col_valid = vld.any(axis=(0, 2))
    if col_valid.any() and not col_valid.all():
        # handle wrap: rotate so the invalid gap starts at column 0
        if col_valid[0] and col_valid[-1]:
            gap_start = np.where(~col_valid)[0]
            shift = -(gap_start[-1] + 1) if len(gap_start) else 0
            # find first invalid after a valid run
            idx = np.where(col_valid & ~np.roll(col_valid, 1))[0]
            if len(idx):
                shift = -idx[0]
            cyl = np.roll(cyl, shift, axis=1)
            vld = np.roll(vld, shift, axis=1)
            col_valid = np.roll(col_valid, shift)
        keep = np.where(col_valid)[0]
        cyl = cyl[:, keep[0]:keep[-1] + 1]
        vld = vld[:, keep[0]:keep[-1] + 1]
    NT = cyl.shape[1]

    # shells
    shells = []
    starts = np.arange(r_lo, r_hi - SHELL_DR + 1 + 1e-6, SHELL_STRIDE)
    for r_s in starts:
        sel = (rs >= r_s) & (rs < r_s + SHELL_DR)
        if sel.sum() == 0:
            continue
        sub = cyl[:, :, sel]
        sv = vld[:, :, sel]
        mip = np.where(sv, sub, 0).max(axis=2)
        vmask = sv.any(axis=2)
        vf = float(vmask.mean())
        if vf < MIN_VALID_FRAC or not vmask.any():
            continue
        vals = mip[vmask]
        p995 = float(np.percentile(vals, 99.5))
        # spatial high-pass contrast: std of (mip - gaussian blur) over valid pixels
        blur = gaussian_filter(np.where(vmask, mip, float(vals.mean())), sigma=6.0)
        hp = (mip - blur)[vmask]
        hp_std = float(hp.std())
        hp_p995 = float(np.percentile(np.abs(hp), 99.5))
        shells.append({
            "r_start": float(r_s), "r_end": float(r_s + SHELL_DR),
            "r_mid": float(r_s + SHELL_DR / 2),
            "valid_frac": vf,
            "shell_mip_max": float(vals.max()),
            "shell_mip_p99_5": p995,
            "highpass_std": hp_std,
            "highpass_abs_p99_5": hp_p995,
            "score": p995 * hp_std,
            "_mip": mip, "_valid": vmask,
        })
    ranked = sorted(shells, key=lambda s: s["score"], reverse=True)
    # non-maximum suppression: keep shells whose r ranges do not overlap a kept one by > half
    top = []
    for s in ranked:
        if all(abs(s["r_start"] - t["r_start"]) >= SHELL_DR for t in top):
            top.append(s)
        if len(top) == 4:
            break

    rec = {
        "scroll": sid, "run": name, "zarr": zp,
        "umbilicus_path": upath, "umbilicus_kind": ukind,
        "voxel_um": vox_um, "shape_zyx": [NZ, NY, NX],
        "global_bounds": {"z": [z0, at["z_max"]], "y": [y0, at["y_max"]], "x": [x0, at["x_max"]]},
        "umbilicus_local_xy_mid": [float(xu[NZ // 2]), float(yu[NZ // 2])],
        "umbilicus_inside_roi_any_z": bool(inside_any),
        "r_min_covered": float(rmin), "r_max_covered": float(rmax),
        "r_sampled": [float(r_lo), float(r_hi)],
        "d_theta_rad": float(dth), "n_theta": int(NT), "n_r": int(len(rs)),
        "n_shells_evaluated": len(shells),
        "max_uint8": int(vol.max()),
        "top4_shells": [{k: v for k, v in s.items() if not k.startswith("_")} for s in top],
        "all_shells": [{k: v for k, v in s.items() if not k.startswith("_")} for s in ranked],
    }

    # per-scroll PNG: top4 shells, each contrast-stretched and raw
    F = font(18); Fs = font(15)
    panels = []
    for rank, s in enumerate(top, 1):
        mip, vm = s["_mip"], s["_valid"]
        a = stretch(mip, vm, 1.0, 99.8)
        b = raw_scale(mip, float(vol.max()), vm)
        # display with z vertical, theta horizontal -> transpose to (theta rows? ) keep z as rows
        lab = (f"#{rank} r=[{s['r_start']:.0f},{s['r_end']:.0f}) vox = "
               f"[{s['r_start']*vox_um/1000:.2f},{s['r_end']*vox_um/1000:.2f}) mm | "
               f"p99.5={s['shell_mip_p99_5']:.1f} hp_std={s['highpass_std']:.2f} score={s['score']:.1f}")
        panels.append((lab, a, b))
    if panels:
        H, W = panels[0][1].shape
        scale = max(1, int(np.ceil(900 / max(W, 1))))
        scale = min(scale, 3)
        pad, labh, titleh = 10, 22, 60
        Wp = W * scale
        canvas = Image.new("L", (2 * Wp + 3 * pad, titleh + len(panels) * (H * scale + labh + pad) + pad), 30)
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 6), f"{sid} ({name}) radial-shell unwrap, zero mesh | umbilicus={ukind} | "
                f"max_uint8={int(vol.max())} | voxel={vox_um} um", fill=255, font=F)
        dr.text((pad, 32), f"left: contrast p1..p99.8   right: raw 0..max({int(vol.max())})   "
                f"rows=z ({NZ}), cols=theta ({NT}, d_theta={dth:.5f} rad)   r sampled [{r_lo:.0f},{r_hi:.0f}] vox", fill=220, font=Fs)
        y = titleh
        for lab, a, b in panels:
            dr.text((pad, y), lab, fill=255, font=Fs)
            y += labh
            ia = Image.fromarray(a).resize((Wp, H * scale), Image.NEAREST)
            ib = Image.fromarray(b).resize((Wp, H * scale), Image.NEAREST)
            canvas.paste(ia, (pad, y))
            canvas.paste(ib, (2 * pad + Wp, y))
            y += H * scale + pad
        png = os.path.join(outdir, f"{sid}_radial_top4.png")
        canvas.save(png)
        rec["png"] = png
    best = top[0] if top else None
    rec["elapsed_s"] = round(time.time() - t0, 1)
    return rec, best


def main():
    ap = argparse.ArgumentParser()
    global RUNS, UMB_OFFICIAL_DIR, UMB_AUTO_DIR, SINGLE
    ap.add_argument("--out", default=os.path.join(HERE, "unwrapped_13scrolls"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--runs-dir", default=RUNS, help="batch mode: directory containing <scroll>_roi*/shard_*/ink3d_uint8.zarr")
    ap.add_argument("--umbilicus-dir", default=UMB_OFFICIAL_DIR, help="batch mode: official umbilicus JSONs <scroll>.json")
    ap.add_argument("--auto-umbilicus-dir", default=UMB_AUTO_DIR, help="batch mode: pure-CT auto umbilicus JSONs used when no official file exists")
    ap.add_argument("--ink-zarr", default=None, help="single mode: path to one ink3d_uint8.zarr (attrs z_min/y_min/x_min required)")
    ap.add_argument("--umbilicus", default=None, help="single mode: umbilicus JSON (official or pure-CT auto)")
    ap.add_argument("--scroll", default=None, help="single mode: scroll id used in output names, e.g. PHerc0800")
    args = ap.parse_args()
    RUNS, UMB_OFFICIAL_DIR, UMB_AUTO_DIR = args.runs_dir, args.umbilicus_dir, args.auto_umbilicus_dir
    os.makedirs(args.out, exist_ok=True)
    recs, bests = [], {}
    names = NAMES
    if args.ink_zarr:
        if not (args.umbilicus and args.scroll):
            ap.error("--ink-zarr requires --umbilicus and --scroll")
        SINGLE = {"zarr": args.ink_zarr, "umbilicus": args.umbilicus, "scroll": args.scroll}
        names = [args.scroll + "_single"]
    elif not os.path.isdir(RUNS):
        ap.error(f"runs dir not found: {RUNS}; pass --runs-dir, or use single mode --ink-zarr/--umbilicus/--scroll")
    for n in names:
        if args.only and args.only not in n:
            continue
        rec, best = process(n, args.out)
        recs.append(rec)
        if best is not None:
            bests[rec["scroll"]] = best
        print(json.dumps({k: rec[k] for k in ["scroll", "umbilicus_kind", "r_sampled", "n_theta", "n_shells_evaluated", "max_uint8", "elapsed_s"]}),
              "top:", [(round(s["r_start"]), round(s["score"], 1), round(s["shell_mip_p99_5"], 1)) for s in rec["top4_shells"]], flush=True)

    # master contact sheet: best strip of top 8 scrolls by best-shell score
    order = sorted([r for r in recs if r["scroll"] in bests], key=lambda r: bests[r["scroll"]]["score"], reverse=True)[:8]
    F = font(22); Fs = font(17)
    tiles = []
    for r in order:
        b = bests[r["scroll"]]
        a = stretch(b["_mip"], b["_valid"], 1.0, 99.8)
        tiles.append((r, b, a))
    if tiles:
        TW = 1400
        rendered = []
        for r, b, a in tiles:
            H, W = a.shape
            sc = TW / W
            rendered.append(Image.fromarray(a).resize((TW, max(1, int(round(H * sc)))), Image.LANCZOS))
        pad, labh, titleh = 14, 52, 50
        total_h = titleh + sum(im.height + labh + pad for im in rendered) + pad
        canvas = Image.new("L", (TW + 2 * pad, total_h), 25)
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 10), "Master: best radial-shell (z, theta) strip of top 8 scrolls by shell score (p99.5 x high-pass std), contrast p1..p99.8", fill=255, font=F)
        y = titleh
        for (r, b, a), im in zip(tiles, rendered):
            vu = r["voxel_um"]
            dr.text((pad, y), f"{r['scroll']}  umbilicus={r['umbilicus_kind']}  r=[{b['r_start']:.0f},{b['r_end']:.0f}) vox "
                    f"= [{b['r_start']*vu/1000:.2f},{b['r_end']*vu/1000:.2f}) mm  max_uint8={r['max_uint8']}  "
                    f"shell p99.5={b['shell_mip_p99_5']:.1f}  hp_std={b['highpass_std']:.2f}  score={b['score']:.1f}", fill=255, font=Fs)
            y += labh
            canvas.paste(im, (pad, y))
            y += im.height + pad
        mp = os.path.join(args.out, "master_top8_unwrapped.png")
        canvas.save(mp)
        print("master:", mp, canvas.size)
    for r in recs:
        r["rank_by_best_shell_score"] = None
    order_all = sorted([r for r in recs if r["scroll"] in bests], key=lambda r: bests[r["scroll"]]["score"], reverse=True)
    for i, r in enumerate(order_all, 1):
        r["rank_by_best_shell_score"] = i
        r["best_shell_score"] = bests[r["scroll"]]["score"]
    json.dump({"scrolls": recs}, open(os.path.join(args.out, "unwrap_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
