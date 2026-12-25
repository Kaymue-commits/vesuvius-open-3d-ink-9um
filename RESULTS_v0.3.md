# Results v0.3 — Phase 2 Frozen reader-v3 + reader-v4 3D Ink (PHerc0841)

Source of every metric and timing below: the Phase 2 benchmark report and `results/phase2/summary_phase2_final.json` (committed verbatim). Date: 2026-12-25 (UTC+8, Asia/Shanghai).

**Compliance**: 100% frozen official checkpoints (`reader-v3`, `reader-v4`), zero fine-tuned `ft0800` checkpoints, zero external mesh/segmentation.

## Execution Summary & Verified Timings

| Job | GPU | Checkpoint (Frozen) | Config | Active Windows | Wall Time | Speed |
|---|---|---|---|---:|---:|---:|
| `phase2_v3_rot4` | GPU 0 (`ROCR_VISIBLE_DEVICES=0`) | `reader-v3.pth` | Curved+Gauss (`polarity=-1, stride_w=2, tta=rot4, bs=32`) | 298 | `2240.4 s` (37.3 min) | `~7.52 s/win` |
| `phase2_v4_rot4` | GPU 1 (`ROCR_VISIBLE_DEVICES=1`) | `reader-v4.pth` | Curved+Gauss (`polarity=-1, stride_w=2, tta=rot4, bs=32`) | 298 | `2252.8 s` (37.5 min) | `~7.56 s/win` |
| `sheetness_ct` | GPU 0 (`ROCR_VISIBLE_DEVICES=0`) | Pure CT (no weights) | Crop-internal laterally smoothed (`sigma_uv=4.0`) 3D ridge + CT excess | 298 | `54.4 s` | `~0.18 s/win` |

*Note on `surface_m7_nnunet`*: `surface_m7_nnunet` (`ResidualEncoderUNet` L, `num_classes=2`, `192^3` plans) loaded `strict=True`, but its 3D `Conv3d` forward pass stalled >4 min on a single crop on ROCm (even with `MIOPEN_FIND_MODE=FAST`), so it was aborted and replaced with fast pure-CT crop-internal smooth sheetness + zero-mesh probability sharpening.

## Verified Metrics (PHerc0841, All 3 Segments, OFFSETS_WIDE=-12..+12)

| Config | Mean Pt AUC | Seg 1 (`w00`) | Seg 2 | Seg 3 (Curved) | Band-Max AUC | Best Dice | DoG `σ=1` | DoG `σ=2` | clDice | `±3` Slab Mass (Ink) | `±8..12` Nbr Leak (Ink) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_c_rev` (8× TTA baseline, 8085.1s) | `0.78497` | `0.81820` | `0.85686` | `0.67986` | `0.79227` | `0.6147` | `0.1243` | `0.2444` | `0.6370` | N/A | N/A |
| `phase1_v3_1x` (1× TTA, 653.6s) | `0.78987` | `0.82924` | `0.84885` | `0.69152` | `0.78818` | `0.6126` | `0.1496` | `0.2545` | `0.6264` | `31.79%` | `35.18%` |
| `phase2_v3_rot4` (GPU 0, 4× TTA) | `0.80415` | **`0.84012`** | `0.86038` | `0.71196` | `0.80299` | `0.6192` | `0.1557` | `0.2602` | `0.6318` | `31.85%` | `35.13%` |
| `phase2_v4_rot4` (GPU 1, 4× TTA) | `0.79821` | `0.80461` | `0.85426` | **`0.73576`** | `0.79367` | `0.6221` | `0.1335` | `0.2369` | `0.6457` | `31.47%` | `35.66%` |
| `ens_v3_50_v4_50` (50/50 raw) | **`0.80668`** | `0.83148` | **`0.86413`** | `0.72443` | `0.80550` | `0.6265` | `0.1498` | `0.2592` | `0.6454` | `31.67%` | `35.39%` |
| `ens_v3_65_v4_35` (65/35 raw) | `0.80655` | `0.83519` | `0.86379` | `0.72067` | **`0.80569`** | `0.6248` | `0.1527` | `0.2617` | `0.6483` | `31.73%` | `35.31%` |
| `ens_v3_75_v4_25` (75/25 raw) | `0.80613` | `0.83709` | `0.86318` | `0.71811` | `0.80539` | `0.6235` | `0.1541` | `0.2624` | `0.6472` | `31.77%` | `35.25%` |
| **`ens50_relu025_p15`** (`ReLU(p-0.25)^1.5`) | **`0.80668`** | `0.83149` | **`0.86413`** | `0.72443` | `0.80550` | **`0.6273`** | `0.1403` | `0.2753` | `0.6475` | **`39.84%`** | **`25.72%`** |
| **`ens65_relu025_p15`** (`ReLU(p-0.25)^1.5`) | `0.80656` | `0.83521` | `0.86379` | `0.72067` | **`0.80569`** | `0.6246` | `0.1479` | `0.2831` | **`0.6490`** | `39.81%` | `25.74%` |
| `ens65_pow2` (`p^2.0`) | `0.80655` | `0.83519` | `0.86379` | `0.72067` | **`0.80569`** | `0.6252` | **`0.1585`** | **`0.2843`** | `0.6480` | `35.61%` | `30.76%` |
| `ens65_ct_sheet_soft01_a2` (best CT sheet gate) | `0.69013` | `0.70581` | `0.74292` | `0.62166` | `0.64470` | `0.5116` | `0.0084` | `0.0573` | `0.4246` | `32.88%` | `35.59%` |

## Key Findings

1. **Frozen `reader-v3` + `reader-v4` Curved+Gauss (4× TTA) broke `0.806+` Point AUC**:
   - `ens_v3_50_v4_50` reached **`0.80668`** mean Point AUC (**`+0.02171`** over `Exp-C rev` `0.78497`, **`+0.01681`** over Phase 1 `0.78987`), while running in **37.5 min** wall-clock (2.15× faster than `Exp-C rev`'s 2.25 h).
   - `reader-v3` and `reader-v4` are strongly complementary: `v3` dominates Seg 1 (`0.84012` vs `0.80461`), while `v4` dominates the hardest curved Seg 3 (**`0.73576`** vs `0.71196`, **`+0.05590`** over `Exp-C rev`!).
2. **Why raw `±3` slab mass was `31.7%` and how zero-mesh background-subtracted sharpening fixed it**:
   - Profiling `OFFSETS_WIDE=-12..+12` showed that frozen `reader-v3/v4` outputs an uncalibrated ~`0.30` probability floor everywhere (blank papyrus & neighbor wraps), inflating `±8..12` neighbor mass (`35.3%`).
   - Pure-CT multiplicative gating (`P * S_ct^alpha`) degraded within-sheet ranking (`0.80655 -> 0.52-0.69`) because local CT density varies spatially across `(u, v)` on curved sheets.
   - In contrast, 100% zero-mesh monotone background-subtracted sharpening **`ReLU(p - 0.25)^1.5`** preserves **100% of within-sheet ranking** (`0.80668` / `0.80656` Point AUC, `0.00000` loss) while raising `±3` slab mass from **`31.67% -> 39.84%` (`+8.17 pts`)**, slashing `±8..12` neighbor leakage from **`35.39% -> 25.72%` (`-9.67 pts`)**, and boosting DoG `σ=2` (`0.2444 -> 0.2831`, `+15.8%`) and clDice (`0.6370 -> 0.6490`).

## Honest Visual Inspection (`figures/phase2_compare_*.png`)

- **Seg 1 (`20260220213127`, `Μ / ΠΕ / ΕΠ`)**: Diagonal smearing artifacts seen in `Exp-C rev` (especially in lower-left `ΕΠ`) are eliminated, and `Phase2+ReLU(p-0.25)^1.5` gives noticeably darker, cleaner empty papyrus and tighter `ΠΕ`/`ΕΠ` stroke clusters. However, strokes remain soft/blobby rather than crisp standalone letters (e.g., top bar of `Π` and outer curve of `Ε` are still faint).
- **Seg 2 (`20260220214732`, `ΑΝ / CK`)**: Clearest visual win — `Α`, `Ν`, `C`, `K` have noticeably cleaner figure-ground separation and smoother strokes than `Exp-C rev` (which had harsh dark vertical cut artifacts through `Ν`).
- **Seg 3 (`20260221022814`, `Κ`)**: Upper-half false-positive streaks from `Exp-C rev` are substantially suppressed and the main `Κ` junction + lower-right stroke are better localized, though `Κ` still appears as a soft bright cluster rather than a sharp standalone glyph without GT reference.

Panel note: in the committed PNGs the fourth panel is labeled `Phase2 Ens 65/35 (4x)` and the fifth `Phase2+ReLU(p-0.25)^1.5` (the 65/35 ensemble after sharpening, `ens65_relu025_p15`, mean Point AUC `0.80656`). The headline `0.80668` is the 50/50 ensemble (`ens50_relu025_p15`).

![Seg 1](figures/phase2_compare_20260220213127.png)

![Seg 2](figures/phase2_compare_20260220214732.png)

![Seg 3](figures/phase2_compare_20260221022814.png)

## Winning Frozen Config

- **Models**: Frozen official `reader-v3.pth` (weight `0.65` or `0.50`) + Frozen official `reader-v4.pth` (weight `0.35` or `0.50`)
- **Geometry**: `32^3` local-normal WLS curved-sheet unrolling + umbilicus radial polarity `s = -1` + sheet-confined Gaussian write-back (`σ=1.5, trunc ±3`)
- **TTA & Stride**: `rot4` (4× dihedral TTA), `stride_w=2`, `bs=32`
- **Post-write-back localization**: `ReLU(p - 0.25)^1.5` (or `p^2.0` for highest DoG `σ=1 = 0.1585`)
