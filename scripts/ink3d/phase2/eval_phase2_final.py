#!/usr/bin/env python3
"""Final Phase 2 evaluation + clean 5-panel PNGs comparing:
GT | Exp-C rev (8x) | Phase 1 v3 (1x) | Phase 2 Ens (4x) | Phase 2 Ens + Zero-Mesh BgSub Gating
"""
import argparse
import json, sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))
from eval_phase2 import eval_bands_dict, load_bands, wide_to_9, make_panel_pngs, SEGMENTS_0841

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--base", type=Path, default=Path("."), help="Directory containing step3_curved/ and phase2/")
ap.add_argument("--points-npz", type=Path, default=Path("bench_0841/points_0841_9um.npz"))
ap.add_argument("--exp-c-rev", type=Path, default=Path("runs/exp_c/exp_c_reader_v3_rev_preds.npz"))
ap.add_argument("--out-dir", type=Path, default=None, help="Default: <base>/phase2/eval_final")
args = ap.parse_args()
base = args.base
p2 = base / "phase2"
out_dir = args.out_dir or (p2 / "eval_final")
out_dir.mkdir(parents=True, exist_ok=True)
pts = np.load(args.points_npz)

exp_c_9 = load_bands(args.exp_c_rev)
p1_w = load_bands(base / "step3_curved/step3_curved_gauss_wide25.npz")
v3_w = load_bands(p2 / "v3_rot4/step3_curved_gauss_wide25.npz")
v4_w = load_bands(p2 / "v4_rot4/step3_curved_gauss_wide25.npz")

ens50 = {s: 0.50 * v3_w[s] + 0.50 * v4_w[s] for s in SEGMENTS_0841}
ens65 = {s: 0.65 * v3_w[s] + 0.35 * v4_w[s] for s in SEGMENTS_0841}
ens75 = {s: 0.75 * v3_w[s] + 0.25 * v4_w[s] for s in SEGMENTS_0841}

ens50_relu25 = {s: np.maximum(ens50[s] - 0.25, 0.0) ** 1.5 for s in SEGMENTS_0841}
ens65_relu25 = {s: np.maximum(ens65[s] - 0.25, 0.0) ** 1.5 for s in SEGMENTS_0841}
ens65_pow2 = {s: np.clip(ens65[s], 0.0, 1.0) ** 2.0 for s in SEGMENTS_0841}

# Also include best CT sheetness result for complete honesty in report
sh = np.load(p2 / "sheetness_ct_wide25.npz")
ct_soft = {s: np.clip(ens65[s], 0.0, 1.0) * (0.1 + 0.9 * (np.clip(sh[f"{s}__comb"], 0.0, 1.0) ** 2.0)) for s in SEGMENTS_0841}

results = {
    "exp_c_rev": eval_bands_dict(exp_c_9, pts, None),
    "phase1_v3_1x": eval_bands_dict(wide_to_9(p1_w), pts, p1_w),
    "phase2_v3_rot4": eval_bands_dict(wide_to_9(v3_w), pts, v3_w),
    "phase2_v4_rot4": eval_bands_dict(wide_to_9(v4_w), pts, v4_w),
    "ens_v3_50_v4_50": eval_bands_dict(wide_to_9(ens50), pts, ens50),
    "ens_v3_65_v4_35": eval_bands_dict(wide_to_9(ens65), pts, ens65),
    "ens_v3_75_v4_25": eval_bands_dict(wide_to_9(ens75), pts, ens75),
    "ens50_relu025_p15": eval_bands_dict(wide_to_9(ens50_relu25), pts, ens50_relu25),
    "ens65_relu025_p15": eval_bands_dict(wide_to_9(ens65_relu25), pts, ens65_relu25),
    "ens65_pow2": eval_bands_dict(wide_to_9(ens65_pow2), pts, ens65_pow2),
    "ens65_ct_sheet_soft01_a2": eval_bands_dict(wide_to_9(ct_soft), pts, ct_soft),
}

(out_dir / "summary_phase2_final.json").write_text(json.dumps(results, indent=2))

for k, v in results.items():
    m = v["mean"]
    segs = [v["segments"][s]["point_auc"] for s in SEGMENTS_0841]
    sl = m.get("sheet_loc_ink_in_slab_pct", None)
    nb = m.get("sheet_loc_ink_neighbor_pct", None)
    sl_s = f"{sl:5.2f}%" if sl is not None else "  N/A "
    nb_s = f"{nb:5.2f}%" if nb is not None else "  N/A "
    print(f"{k:26s} | Pt={m['point_auc']:.5f} ({segs[0]:.5f}/{segs[1]:.5f}/{segs[2]:.5f}) | BM={m['band_max_auc']:.5f} | Dice={m['point_best_dice']:.4f} | DoG1={m['dog_corr_s1']:.4f} | DoG2={m['dog_corr_s2']:.4f} | clD={m['cldice']:.4f} | Slab={sl_s} | Nbr={nb_s}")

make_panel_pngs(
    pts,
    [
        ("Exp-C rev (8x)", exp_c_9),
        ("Phase1 v3 (1x)", wide_to_9(p1_w)),
        ("Phase2 Ens 65/35 (4x)", wide_to_9(ens65)),
        ("Phase2+ReLU(p-0.25)^1.5", wide_to_9(ens65_relu25)),
    ],
    out_dir,
)
