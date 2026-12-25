#!/usr/bin/env python3
"""Evaluate Step 2 & Step 3 predictions:
- Exact Mann-Whitney point AUC, band-max AUC, Dice (matching eval_ink3d.py)
- Sheet Localization metric (% mass in +-3 slab vs neighbor leakage in +-8..12)
- Readability proxies: multiscale DoG correlation (sigma=1,2,4) + clDice (skeleton overlap)
- Side-by-side PNG comparisons: GT vs Exp-C rev vs Step 2 Radial vs Step 3 Curved+Gauss vs Step 3 Curved+PeakGauss
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

SEGMENTS_0841 = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
OFFSETS_9UM = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
OFFSETS_WIDE = tuple(range(-12, 13))


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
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


def best_dice_and_thresh(prob: np.ndarray, ink: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    ok = mask & np.isfinite(prob)
    p = prob[ok].astype(np.float64)
    y = ink[ok].astype(bool)
    if p.size == 0 or y.sum() == 0:
        return float("nan"), 0.5
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 37), np.quantile(p, np.linspace(0.1, 0.95, 18))]))
    best_d, best_t = -1.0, 0.5
    for th in grid:
        pred = p >= th
        inter = float(np.logical_and(pred, y).sum())
        denom = float(pred.sum() + y.sum())
        d = 2.0 * inter / denom if denom > 0 else 0.0
        if d > best_d:
            best_d, best_t = d, float(th)
    return best_d, best_t


def dog_correlation(pred_hw: np.ndarray, gt_hw: np.ndarray, mask_hw: np.ndarray, sigmas=(1.0, 2.0, 4.0)) -> dict[str, float]:
    """Multiscale DoG band-pass Pearson correlation inside mask."""
    p = np.where(mask_hw & np.isfinite(pred_hw), pred_hw, 0.0).astype(np.float64)
    g = np.where(mask_hw, gt_hw.astype(np.float64), 0.0)
    ok = mask_hw & np.isfinite(pred_hw)
    out = {}
    for s in sigmas:
        p_dog = ndimage.gaussian_filter(p, sigma=s) - ndimage.gaussian_filter(p, sigma=1.6 * s)
        g_dog = ndimage.gaussian_filter(g, sigma=s) - ndimage.gaussian_filter(g, sigma=1.6 * s)
        pv = p_dog[ok] - p_dog[ok].mean()
        gv = g_dog[ok] - g_dog[ok].mean()
        denom = float(np.linalg.norm(pv) * np.linalg.norm(gv))
        out[f"dog_corr_s{int(s)}"] = round(float(np.dot(pv, gv) / denom) if denom > 1e-12 else 0.0, 5)
    return out


def morphological_skeleton(bw: np.ndarray) -> np.ndarray:
    """Pure scipy binary morphological skeleton (Zhang-Suen-free, fast & deterministic)."""
    try:
        from skimage.morphology import skeletonize
        return skeletonize(bw.astype(bool))
    except Exception:
        # Fallback: distance-transform ridge skeleton
        dist = ndimage.distance_transform_edt(bw)
        local_max = dist == ndimage.maximum_filter(dist, size=3)
        return bw & local_max & (dist >= 1.0)


def cldice_metric(pred_hw: np.ndarray, gt_hw: np.ndarray, mask_hw: np.ndarray, thresh: float) -> dict[str, float]:
    ok = mask_hw & np.isfinite(pred_hw)
    vp = (pred_hw >= thresh) & ok
    vl = gt_hw.astype(bool) & ok
    if vp.sum() == 0 or vl.sum() == 0:
        return {"tprec": 0.0, "tsens": 0.0, "cldice": 0.0}
    sp = morphological_skeleton(vp)
    sl = morphological_skeleton(vl)
    tprec = float((sp & vl).sum()) / max(float(sp.sum()), 1.0)
    tsens = float((sl & vp).sum()) / max(float(sl.sum()), 1.0)
    cl = (2.0 * tprec * tsens / (tprec + tsens)) if (tprec + tsens) > 1e-12 else 0.0
    return {"tprec": round(tprec, 5), "tsens": round(tsens, 5), "cldice": round(cl, 5)}


def sheet_localization_wide(band_wide: np.ndarray, ink_hw: np.ndarray, mask_hw: np.ndarray) -> dict[str, float]:
    """Measure % predicted probability mass inside GT recto slab (|off|<=3) vs neighbor sheets (|off| in [8,12])
    on ink pixels and on all valid mask pixels.
    """
    # band_wide shape: (25, H, W) corresponding to OFFSETS_WIDE = -12..+12
    idx_slab = [i for i, o in enumerate(OFFSETS_WIDE) if abs(o) <= 3]
    idx_nbr = [i for i, o in enumerate(OFFSETS_WIDE) if abs(o) >= 8]
    out = {}
    for label, sel in (("all_mask", mask_hw), ("ink_only", mask_hw & ink_hw)):
        vals = band_wide[:, sel]  # (25, N)
        finite = np.all(np.isfinite(vals), axis=0)
        vals = np.maximum(vals[:, finite], 0.0)
        total = float(vals.sum())
        if total <= 1e-12:
            out[f"{label}_in_slab_pct"] = 0.0
            out[f"{label}_neighbor_pct"] = 0.0
        else:
            out[f"{label}_in_slab_pct"] = round(100.0 * float(vals[idx_slab].sum()) / total, 2)
            out[f"{label}_neighbor_pct"] = round(100.0 * float(vals[idx_nbr].sum()) / total, 2)
    return out


def eval_pred_npz(pred_npz: Path, pts_data, wide_npz: Path | None = None) -> dict:
    p = np.load(pred_npz)
    w = np.load(wide_npz) if (wide_npz and wide_npz.exists()) else None
    per_seg = {}
    for seg in SEGMENTS_0841:
        band = p[f"{seg}__band"]  # (9, H, W)
        ink = pts_data[f"{seg}__ink"].astype(bool)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        c0 = band[4]  # offset 0
        bmax = np.nanmax(band, axis=0)
        ok0 = mask & np.isfinite(c0)
        okb = mask & np.isfinite(bmax)
        p_auc = roc_auc(c0[ok0 & ink], c0[ok0 & ~ink])
        bm_auc = roc_auc(bmax[okb & ink], bmax[okb & ~ink])
        p_dice, p_th = best_dice_and_thresh(c0, ink, mask)
        bm_dice, bm_th = best_dice_and_thresh(bmax, ink, mask)
        dogs = dog_correlation(c0, ink, mask)
        cld = cldice_metric(c0, ink, mask, p_th)
        entry = {
            "point_auc": round(p_auc, 5),
            "band_max_auc": round(bm_auc, 5),
            "point_best_dice": round(p_dice, 5),
            "point_best_thresh": round(p_th, 4),
            "band_max_best_dice": round(bm_dice, 5),
            **dogs,
            **cld,
        }
        if w is not None:
            entry["sheet_loc"] = sheet_localization_wide(w[f"{seg}__band"], ink, mask)
        per_seg[seg] = entry

    mean = {
        k: round(float(np.mean([per_seg[s][k] for s in SEGMENTS_0841])), 5)
        for k in ("point_auc", "band_max_auc", "point_best_dice", "band_max_best_dice", "dog_corr_s1", "dog_corr_s2", "dog_corr_s4", "cldice")
    }
    if w is not None:
        mean["sheet_loc_all_in_slab_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["all_mask_in_slab_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_all_neighbor_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["all_mask_neighbor_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_ink_in_slab_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["ink_only_in_slab_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_ink_neighbor_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["ink_only_neighbor_pct"] for s in SEGMENTS_0841])), 2)
    return {"mean": mean, "segments": per_seg}


def norm_u8(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(arr.shape, dtype=np.uint8)
    ok = mask & np.isfinite(arr)
    if not ok.any():
        return out
    v = arr[ok]
    lo, hi = np.percentile(v, [2, 99])
    if hi <= lo + 1e-6:
        lo, hi = float(v.min()), float(v.max())
    if hi <= lo + 1e-6:
        return out
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[ok] = (scaled[ok] * 255.0).astype(np.uint8)
    return out


def make_comparison_pngs(pts_data, panels: list[tuple[str, Path]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = [(name, np.load(path)) for name, path in panels if path.exists()]
    for seg in SEGMENTS_0841:
        ink = pts_data[f"{seg}__ink"].astype(bool)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        H, W = mask.shape
        # Scale up small segments for clear visual inspection
        scale = 2 if max(H, W) < 350 else 1
        h_s, w_s = H * scale, W * scale
        pad = 12
        hdr = 28
        imgs = [("GT Ink", (ink.astype(np.uint8) * 255))]
        for name, npz in loaded:
            band = npz[f"{seg}__band"]
            imgs.append((name, norm_u8(band[4], mask)))

        n = len(imgs)
        canvas = Image.new("RGB", (n * w_s + (n + 1) * pad, h_s + hdr + pad), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for i, (label, arr) in enumerate(imgs):
            im = Image.fromarray(arr, mode="L").resize((w_s, h_s), Image.NEAREST).convert("RGB")
            x0 = pad + i * (w_s + pad)
            canvas.paste(im, (x0, hdr))
            draw.text((x0 + 4, 6), label, fill=(240, 240, 240))
        short = seg.split("-")[0]
        out_path = out_dir / f"compare_{short}.png"
        canvas.save(out_path)
        print(f"Saved {out_path} ({canvas.size})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points-npz", type=Path, default=Path("bench_0841/points_0841_9um.npz"))
    p.add_argument("--exp-c-rev", type=Path, default=Path("runs/exp_c/exp_c_reader_v3_rev_preds.npz"))
    p.add_argument("--step2-pos", type=Path, default=Path("step2_radial/step2_s_pos1_preds.npz"))
    p.add_argument("--step2-neg", type=Path, default=Path("step2_radial/step2_s_neg1_preds.npz"))
    p.add_argument("--step3-gauss", type=Path, default=Path("step3_curved/step3_curved_gauss_preds.npz"))
    p.add_argument("--step3-gauss-wide", type=Path, default=Path("step3_curved/step3_curved_gauss_wide25.npz"))
    p.add_argument("--step3-peak", type=Path, default=Path("step3_curved/step3_curved_peak_gauss_preds.npz"))
    p.add_argument("--step3-peak-wide", type=Path, default=Path("step3_curved/step3_curved_peak_gauss_wide25.npz"))
    p.add_argument("--out-dir", type=Path, default=Path("eval_out"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pts_data = np.load(args.points_npz)

    results = {}
    for name, path, wpath in [
        ("exp_c_rev", args.exp_c_rev, None),
        ("step2_s_pos1", args.step2_pos, None),
        ("step2_s_neg1", args.step2_neg, None),
        ("step3_curved_gauss", args.step3_gauss, args.step3_gauss_wide),
        ("step3_curved_peak_gauss", args.step3_peak, args.step3_peak_wide),
    ]:
        if path.exists():
            results[name] = eval_pred_npz(path, pts_data, wpath)
            print(f"=== {name} ===")
            print(json.dumps(results[name]["mean"], indent=2))

    (args.out_dir / "summary_step1_3.json").write_text(json.dumps(results, indent=2))
    make_comparison_pngs(
        pts_data,
        [
            ("Exp-C rev", args.exp_c_rev),
            ("Step3 Curved+Gauss", args.step3_gauss),
            ("Step3 Curved+PeakG", args.step3_peak),
        ],
        args.out_dir,
    )


if __name__ == "__main__":
    main()
