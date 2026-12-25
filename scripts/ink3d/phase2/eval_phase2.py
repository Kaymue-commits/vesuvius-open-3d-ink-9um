#!/usr/bin/env python3
"""Phase 2 Full Evaluation, Ensemble, Smooth Crop-Internal Sheet Gating & Side-by-Side Plots."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_and_plot_step1_3 import (
    OFFSETS_9UM,
    OFFSETS_WIDE,
    SEGMENTS_0841,
    best_dice_and_thresh,
    cldice_metric,
    dog_correlation,
    norm_u8,
    roc_auc,
    sheet_localization_wide,
)

IDX9 = [OFFSETS_WIDE.index(o) for o in OFFSETS_9UM]


def eval_bands_dict(bands_9: dict[str, np.ndarray], pts_data, bands_wide: dict[str, np.ndarray] | None = None) -> dict:
    per_seg = {}
    for seg in SEGMENTS_0841:
        band = bands_9[seg]
        ink = pts_data[f"{seg}__ink"].astype(bool)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        c0 = band[4]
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
        if bands_wide is not None:
            entry["sheet_loc"] = sheet_localization_wide(bands_wide[seg], ink, mask)
        per_seg[seg] = entry

    mean = {
        k: round(float(np.mean([per_seg[s][k] for s in SEGMENTS_0841])), 5)
        for k in ("point_auc", "band_max_auc", "point_best_dice", "band_max_best_dice", "dog_corr_s1", "dog_corr_s2", "dog_corr_s4", "cldice")
    }
    if bands_wide is not None:
        mean["sheet_loc_all_in_slab_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["all_mask_in_slab_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_all_neighbor_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["all_mask_neighbor_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_ink_in_slab_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["ink_only_in_slab_pct"] for s in SEGMENTS_0841])), 2)
        mean["sheet_loc_ink_neighbor_pct"] = round(float(np.mean([per_seg[s]["sheet_loc"]["ink_only_neighbor_pct"] for s in SEGMENTS_0841])), 2)
    return {"mean": mean, "segments": per_seg}


def load_bands(npz_path: Path) -> dict[str, np.ndarray]:
    d = np.load(npz_path)
    return {seg: d[f"{seg}__band"].astype(np.float32) for seg in SEGMENTS_0841}


def wide_to_9(bw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {seg: bw[seg][IDX9] for seg in SEGMENTS_0841}


def make_panel_pngs(pts_data, panels: list[tuple[str, dict[str, np.ndarray]]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for seg in SEGMENTS_0841:
        ink = pts_data[f"{seg}__ink"].astype(bool)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        H, W = mask.shape
        scale = 2 if max(H, W) < 350 else 1
        h_s, w_s = H * scale, W * scale
        pad, hdr = 12, 30
        imgs = [("GT Ink", (ink.astype(np.uint8) * 255))]
        for label, bdict in panels:
            imgs.append((label, norm_u8(bdict[seg][4], mask)))
        n = len(imgs)
        canvas = Image.new("RGB", (n * w_s + (n + 1) * pad, h_s + hdr + pad), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for i, (label, arr) in enumerate(imgs):
            im = Image.fromarray(arr, mode="L").resize((w_s, h_s), Image.NEAREST).convert("RGB")
            x0 = pad + i * (w_s + pad)
            canvas.paste(im, (x0, hdr))
            draw.text((x0 + 4, 8), label, fill=(240, 240, 240))
        short = seg.split("-")[0]
        out_path = out_dir / f"phase2_compare_{short}.png"
        canvas.save(out_path)
        print(f"Saved {out_path} ({canvas.size})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("."), help="Directory containing step3_curved/ and phase2/")
    ap.add_argument("--points-npz", type=Path, default=Path("bench_0841/points_0841_9um.npz"))
    ap.add_argument("--exp-c-rev", type=Path, default=Path("runs/exp_c/exp_c_reader_v3_rev_preds.npz"))
    ap.add_argument("--out-dir", type=Path, default=None, help="Default: <base>/phase2/eval_out")
    args = ap.parse_args()
    base = args.base
    p2 = base / "phase2"
    out_dir = args.out_dir or (p2 / "eval_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    pts_data = np.load(args.points_npz)

    exp_c_9 = load_bands(args.exp_c_rev)
    p1_w = load_bands(base / "step3_curved/step3_curved_gauss_wide25.npz")
    v3_w = load_bands(p2 / "v3_rot4/step3_curved_gauss_wide25.npz")
    v4_w = load_bands(p2 / "v4_rot4/step3_curved_gauss_wide25.npz")
    sheet_npz = np.load(p2 / "sheetness_ct_wide25.npz")

    results: dict[str, dict] = {}
    results["exp_c_rev"] = eval_bands_dict(exp_c_9, pts_data, None)
    results["phase1_v3_1x"] = eval_bands_dict(wide_to_9(p1_w), pts_data, p1_w)
    results["phase2_v3_rot4"] = eval_bands_dict(wide_to_9(v3_w), pts_data, v3_w)
    results["phase2_v4_rot4"] = eval_bands_dict(wide_to_9(v4_w), pts_data, v4_w)

    # Ensembles (v3 + v4)
    ens_candidates: dict[str, dict[str, np.ndarray]] = {}
    for w3 in (0.50, 0.65, 0.75):
        w4 = round(1.0 - w3, 2)
        name = f"ens_v3_{int(w3*100)}_v4_{int(w4*100)}"
        bw = {seg: w3 * v3_w[seg] + w4 * v4_w[seg] for seg in SEGMENTS_0841}
        ens_candidates[name] = bw
        results[name] = eval_bands_dict(wide_to_9(bw), pts_data, bw)

    # Pick best ungated model by point_auc
    ungated_keys = ["phase2_v3_rot4", "phase2_v4_rot4"] + list(ens_candidates.keys())
    best_ungated_key = max(ungated_keys, key=lambda k: results[k]["mean"]["point_auc"])
    best_ungated_w = {"phase2_v3_rot4": v3_w, "phase2_v4_rot4": v4_w, **ens_candidates}[best_ungated_key]
    print(f"Best ungated: {best_ungated_key} -> point_auc={results[best_ungated_key]['mean']['point_auc']}")

    # Sheetness gating sweep on best ungated model (100% crop-internal CT sheetness)
    gated_candidates: dict[str, dict[str, np.ndarray]] = {}
    for cue in ("hess", "ct", "comb"):
        for alpha in (0.5, 1.0, 2.0):
            for gamma in (1.0, 1.5, 2.0):
                if gamma > 1.0 and cue != "comb":
                    continue
                name = f"gate_{cue}_a{alpha}_g{gamma}"
                bw = {}
                for seg in SEGMENTS_0841:
                    s = np.clip(sheet_npz[f"{seg}__{cue}"].astype(np.float32), 0.0, 1.0)
                    p = np.clip(best_ungated_w[seg], 0.0, 1.0)
                    bw[seg] = (p ** gamma) * (s ** alpha)
                gated_candidates[name] = bw
                results[name] = eval_bands_dict(wide_to_9(bw), pts_data, bw)

    # Also test soft-floor sheetness gating (eps=0.1) for best cue
    for cue in ("ct", "comb"):
        for alpha in (0.5, 1.0, 2.0):
            name = f"gate_{cue}_soft01_a{alpha}"
            bw = {}
            for seg in SEGMENTS_0841:
                s = np.clip(sheet_npz[f"{seg}__{cue}"].astype(np.float32), 0.0, 1.0)
                p = np.clip(best_ungated_w[seg], 0.0, 1.0)
                bw[seg] = p * (0.1 + 0.9 * (s ** alpha))
            gated_candidates[name] = bw
            results[name] = eval_bands_dict(wide_to_9(bw), pts_data, bw)

    # Print compact table
    print("\n=== PHASE 2 SUMMARY TABLE ===")
    hdr = f"{'Config':28s} | {'PtAUC':7s} | {'BMaxAUC':7s} | {'Dice':6s} | {'DoG1':6s} | {'clDice':6s} | {'Slab%':6s} | {'Nbr%':6s}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in results.items():
        m = v["mean"]
        sl = f"{m.get('sheet_loc_ink_in_slab_pct', float('nan')):5.2f}%" if "sheet_loc_ink_in_slab_pct" in m else "  N/A "
        nb = f"{m.get('sheet_loc_ink_neighbor_pct', float('nan')):5.2f}%" if "sheet_loc_ink_neighbor_pct" in m else "  N/A "
        print(f"{k:28s} | {m['point_auc']:7.5f} | {m['band_max_auc']:7.5f} | {m['point_best_dice']:6.4f} | {m['dog_corr_s1']:6.4f} | {m['cldice']:6.4f} | {sl} | {nb}")

    # Pick best gated config that maintains high point_auc (>= best_ungated - 0.015) while maximizing slab%
    base_auc = results[best_ungated_key]["mean"]["point_auc"]
    viable = [k for k in gated_candidates if results[k]["mean"]["point_auc"] >= base_auc - 0.015]
    if viable:
        best_gated_key = max(viable, key=lambda k: (results[k]["mean"]["sheet_loc_ink_in_slab_pct"], results[k]["mean"]["point_auc"]))
    else:
        best_gated_key = max(gated_candidates, key=lambda k: results[k]["mean"]["point_auc"])
    print(f"\nBest gated: {best_gated_key} -> {results[best_gated_key]['mean']}")

    summary = {
        "best_ungated": best_ungated_key,
        "best_gated": best_gated_key,
        "results": results,
    }
    (out_dir / "summary_phase2.json").write_text(json.dumps(summary, indent=2))

    # Save best ungated & best gated npz
    np.savez_compressed(out_dir / "best_ungated_wide25.npz", **{f"{s}__band": best_ungated_w[s] for s in SEGMENTS_0841})
    np.savez_compressed(out_dir / "best_gated_wide25.npz", **{f"{s}__band": gated_candidates[best_gated_key][s] for s in SEGMENTS_0841})

    # Generate side-by-side PNGs
    make_panel_pngs(
        pts_data,
        [
            ("Exp-C rev (8x)", exp_c_9),
            ("Phase1 v3 (1x)", wide_to_9(p1_w)),
            (f"Phase2 {best_ungated_key}", wide_to_9(best_ungated_w)),
            (f"Phase2+{best_gated_key}", wide_to_9(gated_candidates[best_gated_key])),
        ],
        out_dir,
    )


if __name__ == "__main__":
    main()
