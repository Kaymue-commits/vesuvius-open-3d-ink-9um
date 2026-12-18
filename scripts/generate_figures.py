#!/usr/bin/env python3
"""Generate comparison figures for vesuvius-open-3d-ink-9um v0.2 (pure NumPy + Pillow).

1. figures/dataset_5scrolls_ct_vs_labels.png
   All 5 eligible non-holdout scrolls: native ~8-9 um CT slice, CT + supervised surface +
   organizer 20260918 ink overlay, and 3D-to-2D sheet projection of ink labels.

2. figures/benchmark_0841_methods_comparison.png (when --bench-dir is provided)
   Side-by-side real-data comparison on held-out PHerc0841 (9.366 um):
   Organizer GT vs official scrollprize/stos vs stos_9um_exp2 vs official scrollprize/ink_3d_dino_guided.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _dilate3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def _magma_rgb(v: np.ndarray) -> np.ndarray:
    """Piecewise-linear magma-like colormap for [0, 1] float array -> uint8 (..., 3)."""
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array([
        [0, 0, 4],
        [81, 18, 124],
        [182, 54, 121],
        [251, 136, 97],
        [252, 253, 191],
    ], dtype=np.float32)
    vc = np.clip(v, 0.0, 1.0)
    rgb = np.empty(vc.shape + (3,), dtype=np.float32)
    for ch in range(3):
        rgb[..., ch] = np.interp(vc, stops, colors[:, ch])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _to_pil(arr_rgb: np.ndarray, size: tuple[int, int]) -> Image.Image:
    im = Image.fromarray(arr_rgb.astype(np.uint8), mode="RGB")
    return im.resize(size, resample=Image.Resampling.NEAREST)


def render_dataset_figure(root: Path, out_path: Path) -> None:
    inv = json.loads((root / "data/scroll_inventory.json").read_text())
    with open(root / "data/manifest.csv") as f:
        rows = list(csv.DictReader(f))

    by_scroll: dict[str, dict] = {}
    for r in rows:
        if r["sample_file"]:
            s = r["scroll"]
            if s not in by_scroll or int(r["ink_points"]) > int(by_scroll[s]["ink_points"]):
                by_scroll[s] = r

    scroll_meta = {s["scroll"]: s for s in inv["scrolls"]}
    scrolls = [s["scroll"] for s in inv["scrolls"]]

    cell_w, cell_h = 340, 340
    pad_x, pad_y = 24, 22
    label_h = 34
    header_h = 72
    footer_h = 32
    cols = 3
    nrows = len(scrolls)

    W = pad_x + cols * (cell_w + pad_x)
    H = header_h + nrows * (cell_h + label_h + pad_y) + footer_h
    canvas = Image.new("RGB", (W, H), (15, 17, 23))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_lbl = _load_font(13, bold=True)
    f_foot = _load_font(12, bold=False)

    draw.text(
        (pad_x, 14),
        f"Open 3D Ink Labels (~8-9 um) v0.2 — All {inv['total_scrolls']} Eligible Non-Holdout Scrolls",
        fill=(245, 247, 250),
        font=f_title,
    )
    draw.text(
        (pad_x, 42),
        f"{inv['total_segments']} organizer-labeled segments | {inv['total_cubes_128']:,} cubes (128^3) | "
        f"{inv['total_supervised_points']:,} supervised pts | {inv['total_ink_points']:,} ink pts | 0 holdout scrolls",
        fill=(170, 182, 200),
        font=f_sub,
    )

    axis_names = ["Z", "Y", "X"]
    for i, s in enumerate(scrolls):
        row = by_scroll[s]
        meta = scroll_meta[s]
        d = np.load(root / row["sample_file"])
        ct = d["ct"]
        sup = d["sup"] > 0
        ink = d["ink"] > 0

        best_axis, best_idx, best_cnt = 0, 64, -1
        for ax_id in (0, 1, 2):
            counts = ink.sum(axis=tuple(a for a in (0, 1, 2) if a != ax_id))
            idx = int(np.argmax(counts))
            if int(counts[idx]) > best_cnt:
                best_axis, best_idx, best_cnt = ax_id, idx, int(counts[idx])

        ct_sl = np.take(ct, best_idx, axis=best_axis)
        sup_sl = np.take(sup, best_idx, axis=best_axis)
        ink_sl = np.take(ink, best_idx, axis=best_axis)

        lo, hi = np.percentile(ct_sl, [1, 99])
        ct_u8 = np.clip((ct_sl.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
        panel0 = np.stack([ct_u8, ct_u8, ct_u8], axis=-1)

        panel1 = panel0.astype(np.float32)
        sup_vis = _dilate3x3(sup_sl)
        ink_vis = _dilate3x3(ink_sl)
        panel1[sup_vis] = panel1[sup_vis] * 0.35 + np.array([0.0, 215.0, 245.0]) * 0.65
        panel1[ink_vis] = np.array([255.0, 95.0, 20.0])

        proj_areas = [int(sup.any(axis=a).sum()) for a in (0, 1, 2)]
        p_ax = int(np.argmax(proj_areas))
        ct_mip = ct.mean(axis=p_ax).astype(np.float32)
        lo2, hi2 = np.percentile(ct_mip, [2, 98])
        ct_mip_u8 = np.clip((ct_mip - lo2) / max(hi2 - lo2, 1.0) * 255.0, 0, 255)
        panel2 = np.stack([ct_mip_u8, ct_mip_u8, ct_mip_u8], axis=-1) * 0.55
        sup_p = sup.any(axis=p_ax)
        ink_p = ink.any(axis=p_ax)
        panel2[sup_p] = panel2[sup_p] * 0.35 + np.array([25.0, 165.0, 245.0]) * 0.65
        panel2[ink_p] = np.array([255.0, 210.0, 25.0])

        titles = [
            f"{s} ({meta['voxel_um']:.2f} um) — CT ({axis_names[best_axis]}={best_idx})",
            "CT + Supervised Surface (cyan) + Ink (orange)",
            f"3D Proj ({axis_names[p_ax]}) | {meta['cubes_128_count']:,} cubes, {meta['total_supervised_points']:,} pts",
        ]
        y_top = header_h + i * (cell_h + label_h + pad_y)
        for c, (arr, title) in enumerate(zip((panel0, panel1, panel2), titles)):
            x0 = pad_x + c * (cell_w + pad_x)
            draw.text((x0, y_top + 6), title, fill=(235, 240, 248), font=f_lbl)
            im = _to_pil(arr, (cell_w, cell_h))
            canvas.paste(im, (x0, y_top + label_h))
            draw.rectangle([x0, y_top + label_h, x0 + cell_w - 1, y_top + label_h + cell_h - 1], outline=(55, 65, 82))

    draw.text(
        (pad_x, H - 24),
        "Source: vesuvius-open-3d-ink-9um v0.2 sample cubes (data/samples/*.npz). Exact half-cell canvasmap projection (PR #2877).",
        fill=(140, 150, 168),
        font=f_foot,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[OK] Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


def render_benchmark_figure(root: Path, bench_dir: Path, out_path: Path) -> None:
    pts = np.load(bench_dir / "points_0841_9um.npz")
    p_stos = np.load(bench_dir / "g0_stos_official_preds.npz")
    p_exp2 = np.load(bench_dir / "g0_stos_exp2_preds.npz")
    p_dino = np.load(bench_dir / "g0_dino_official_preds.npz")

    j_stos = json.loads((root / "results/g0_stos_official.json").read_text())
    j_exp2 = json.loads((root / "results/g0_stos_exp2.json").read_text())
    j_dino = json.loads((root / "results/g0_dino_official.json").read_text())

    segs = [
        ("20260220213127-w00", "w00 (30,905 pts)"),
        ("20260220214732-auto_grown_20260220144552896", "auto_grown_...896 (18,750 pts)"),
        ("20260221022814-auto_grown_20260220174252405", "auto_grown_...405 (10,558 pts)"),
    ]

    cell_w, cell_h = 310, 310
    pad_x, pad_y = 20, 22
    label_h = 42
    header_h = 78
    footer_h = 34
    cols = 4
    nrows = len(segs)

    W = pad_x + cols * (cell_w + pad_x)
    H = header_h + nrows * (cell_h + label_h + pad_y) + footer_h
    canvas = Image.new("RGB", (W, H), (15, 17, 23))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_lbl = _load_font(12, bold=True)
    f_lbl2 = _load_font(12, bold=False)
    f_foot = _load_font(12, bold=False)

    draw.text(
        (pad_x, 14),
        "Held-Out PHerc0841 (9.366 um, 60,213 strict pts): Organizer GT vs Official 3D Models",
        fill=(245, 247, 250),
        font=f_title,
    )
    draw.text(
        (pad_x, 44),
        "Mean Point AUC / Band-Max (+-4 vox): scrollprize/stos = 0.5506 / 0.5458 | "
        "stos_9um_exp2 = 0.5533 / 0.5567 | ink_3d_dino_guided = 0.5979 / 0.5955 (vs 2D Reader V3 ref 0.875)",
        fill=(170, 182, 200),
        font=f_sub,
    )

    for r, (seg_key, seg_label) in enumerate(segs):
        mask = pts[f"{seg_key}__mask"]
        ink = pts[f"{seg_key}__ink"]
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        m_c = mask[y0:y1, x0:x1]
        i_c = ink[y0:y1, x0:x1]

        gt_rgb = np.full((y1 - y0, x1 - x0, 3), 24, dtype=np.uint8)
        gt_rgb[m_c] = np.array([38, 76, 108], dtype=np.uint8)
        gt_rgb[m_c & i_c] = np.array([255, 215, 38], dtype=np.uint8)

        panels = [
            (gt_rgb, seg_label, "Organizer 20260918 GT (yellow=ink)"),
        ]
        models = [
            ("scrollprize/stos (Official)", p_stos, j_stos),
            ("stos_9um_exp2 (PHerc0139 FT)", p_exp2, j_exp2),
            ("scrollprize/ink_3d_dino_guided", p_dino, j_dino),
        ]
        for mname, p_npz, j_res in models:
            band = p_npz[f"{seg_key}__band"]
            with np.errstate(all="ignore"):
                bmax = np.nanmax(band, axis=0)[y0:y1, x0:x1]
            vals = bmax[m_c]
            lo, hi = np.percentile(vals, [2, 98])
            vis = np.clip(np.nan_to_num((bmax - lo) / max(hi - lo, 1e-6), nan=0.0), 0, 1)
            rgb = _magma_rgb(vis)
            rgb[~m_c] = np.array([20, 22, 28], dtype=np.uint8)
            sm = j_res["segments"][seg_key]
            pt_auc = sm["point_auc"]
            bm_auc = sm.get("band_max_auc", sm.get("band_max_auc_k4", sm.get("band_max_k4", 0.0)))
            panels.append((rgb, mname, f"Pt AUC={pt_auc:.4f} | BM+-4={bm_auc:.4f}"))

        y_top = header_h + r * (cell_h + label_h + pad_y)
        for c, (arr, line1, line2) in enumerate(panels):
            x_left = pad_x + c * (cell_w + pad_x)
            draw.text((x_left, y_top + 2), line1, fill=(240, 244, 250), font=f_lbl)
            draw.text((x_left, y_top + 20), line2, fill=(165, 185, 210), font=f_lbl2)
            # Fit preserving aspect ratio inside cell_w x cell_h
            ih, iw = arr.shape[:2]
            scale = min(cell_w / iw, cell_h / ih)
            nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            im = _to_pil(arr, (nw, nh))
            box = Image.new("RGB", (cell_w, cell_h), (20, 22, 28))
            box.paste(im, ((cell_w - nw) // 2, (cell_h - nh) // 2))
            canvas.paste(box, (x_left, y_top + label_h))
            draw.rectangle([x_left, y_top + label_h, x_left + cell_w - 1, y_top + label_h + cell_h - 1], outline=(55, 65, 82))

    draw.text(
        (pad_x, H - 24),
        "All model predictions are band-max over +-4 voxels along the 9.366 um mesh normal (magma, p2-p98 within supervised mask).",
        fill=(140, 150, 168),
        font=f_foot,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[OK] Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--bench-dir", type=Path, default=None)
    args = p.parse_args()
    render_dataset_figure(args.root, args.root / "figures/dataset_5scrolls_ct_vs_labels.png")
    if args.bench_dir and (args.bench_dir / "points_0841_9um.npz").is_file():
        render_benchmark_figure(args.root, args.bench_dir, args.root / "figures/benchmark_0841_methods_comparison.png")


if __name__ == "__main__":
    main()
