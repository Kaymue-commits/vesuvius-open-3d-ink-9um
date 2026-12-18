#!/usr/bin/env python3
"""Harvest multi-scroll ~8-9 um 3D ink label datasets from public Vesuvius Challenge data.

Maps organizer 20260918 2D human ink labels (drawn on ~2.2-2.4 um canvases) onto native ~8-9 um
3D CT voxel coordinates using the exact half-cell canvasmap resample (C. Thomas & S. Chicoineau /
ScrollPrize/villa PR #2877), eliminating the ~7.5-8 px misalignment of naive index scaling.

v0.2 covers the complete exhaustive set of 5 eligible non-holdout scrolls (17 labeled segments)
with organizer 20260918 ink labels in the public vesuvius-challenge-open-data S3 catalog
(metadata/history/20261215T133518Z/metadata.json, 52 samples audited).

Compliance guard:
- Refuses to harvest any of the 13 Grand Prize / 3D Ink Detection Prize holdout scrolls.
- Refuses to harvest PHercParis4 (kept out of this dataset).
- Refuses to harvest PHerc0841 (reserved strictly as the held-out evaluation benchmark).

License: MIT (code). Derived dataset manifests/samples: CC BY-NC 4.0 (following upstream data).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import zarr

BASE_S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"

HOLDOUT_SCROLLS = frozenset({
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268",
    "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
    "PHerc1218", "PHerc1447", "PHerc1545",
})
EXCLUDED_SCROLLS = frozenset({"PHercParis4", "PHerc0841"})

PILOT_SOURCES: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0139",
        "vol_9um": "20250728140407-9.362um-1.2m-113keV-masked.zarr",
        "um_9": 9.362,
        "segments": [
            (
                "20250108000005-w030_2025010818",
                "20250108000005-on-20260102150214-2.399um.tifxyz",
                "20250108000005-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20250831000000-w040_2025083102",
                "20250831000000-on-20260102150214-2.399um.tifxyz",
                "20250831000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260108000000-w041_2026010816",
                "20260108000000-on-20260102150214-2.399um.tifxyz",
                "20260108000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260112000000-w043_2026011217",
                "20260112000000-on-20260102150214-2.399um.tifxyz",
                "20260112000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260115000000-w044_2026011522",
                "20260115000000-on-20260102150214-2.399um.tifxyz",
                "20260115000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260126000000-w045_2026012619",
                "20260126000000-on-20260102150214-2.399um.tifxyz",
                "20260126000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260302000000-w039_2026030210",
                "20260302000000-on-20260102150214-2.399um.tifxyz",
                "20260302000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
            (
                "20260317000000-w035_2026031718",
                "20260317000000-on-20260102150214-2.399um.tifxyz",
                "20260317000000-on-20250728140407-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260102150214/20260918",
            ),
        ],
    },
    {
        "scroll": "PHerc0814",
        "vol_9um": "20250804134230-9.362um-1.2m-113keV-masked.zarr",
        "um_9": 9.362,
        "segments": [
            (
                "20260226000000-46527_2um_try2",
                "20260226000000-on-20260309142202-2.399um.tifxyz",
                "20260226000000-on-20250804134230-9.362um.tifxyz",
                "ink-labels/2.399um-volume-20260309142202/20260918",
            ),
        ],
    },
    {
        "scroll": "PHerc0500P2",
        "vol_9um": "20250820143440-9.362um-1.2m-113keV-masked.zarr",
        "um_9": 9.362,
        "segments": [
            (
                "20250825181859--1",
                "20250825181859-on-20250526151718-2.215um.tifxyz",
                "20250825181859-on-20250820143440-9.362um.tifxyz",
                "ink-labels/2.215um-volume-20250526151718/20260918",
            ),
        ],
    },
    {
        "scroll": "PHerc0009B",
        "vol_9um": "20250521125136-8.640um-1.2m-116keV-masked.zarr",
        "um_9": 8.640,
        "segments": [
            (
                "20250919125754-auto_grown_20250919055754487_inp_hr",
                "20250919125754-on-20250820154339-2.401um.tifxyz",
                "20250919125754-on-20250521125136-8.64um.tifxyz",
                "ink-labels/2.401um-volume-20250820154339/20260918",
            ),
        ],
    },
    {
        "scroll": "PHerc1667",
        "vol_9um": "20231117161658.zarr",
        "vol_url": "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr",
        "um_9": 7.910,
        "segments": [
            (
                "20240304141531-w013_20240304141531_flatboi",
                "20240304141531-on-20251217075048-2.399um.tifxyz",
                "20240304141531-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
            (
                "20240304144031-w018_20240304144031_flatboi",
                "20240304144031-on-20251217075048-2.399um.tifxyz",
                "20240304144031-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
            (
                "20240304161941-w023_20240304161941_flatboi",
                "20240304161941-on-20251217075048-2.399um.tifxyz",
                "20240304161941-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
            (
                "20251208130119-w028_20251208130119156_flatboi",
                "20251208130119-on-20251217075048-2.399um.tifxyz",
                "20251208130119-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
            (
                "20251212185248-w029_20251212185248662_flatboi",
                "20251212185248-on-20251217075048-2.399um.tifxyz",
                "20251212185248-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
            (
                "20251223230000-w031_2025122323_flatboi",
                "20251223230000-on-20251217075048-2.399um.tifxyz",
                "20251223230000-on-20231117161658-7.91um.tifxyz",
                "ink-labels/2.399um-volume-20251217075048/20260918",
            ),
        ],
    },
]


def assert_scroll_allowed(scroll: str) -> None:
    if scroll in HOLDOUT_SCROLLS:
        raise ValueError(f"COMPLIANCE BLOCK: {scroll} is a Grand Prize / 3D Ink holdout scroll!")
    if scroll in EXCLUDED_SCROLLS:
        raise ValueError(f"COMPLIANCE BLOCK: {scroll} is excluded (held-out benchmark or out of scope)!")


def half_cell_resample_coords(H: int, W: int, H9: int, W9: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact half-cell grid resample from (H, W) high-res mesh to (H9, W9) ~8-9 um mesh."""
    iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    g9y = (iy + 0.5) * (H9 / H) - 0.5
    g9x = (ix + 0.5) * (W9 / W) - 0.5
    return g9y, g9x


def bilinear(grid_HWC: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid_HWC.shape[:2]
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2)
    x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    out = (
        grid_HWC[y0, x0] * (1 - wy) * (1 - wx)
        + grid_HWC[y0 + 1, x0] * wy * (1 - wx)
        + grid_HWC[y0, x0 + 1] * (1 - wy) * wx
        + grid_HWC[y0 + 1, x0 + 1] * wy * wx
    )
    out[~inside] = np.nan
    return out


def voxelize_cube_labels(
    pts_xyz: np.ndarray,
    ink_flags: np.ndarray,
    origin_zyx: tuple[int, int, int],
    side: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Voxelize supervised 3D surface points into (sup_mask, ink_mask) uint8 cubes of shape (side, side, side)."""
    z0, y0, x0 = origin_zyx
    lz = np.rint(pts_xyz[:, 2]).astype(np.int64) - z0
    ly = np.rint(pts_xyz[:, 1]).astype(np.int64) - y0
    lx = np.rint(pts_xyz[:, 0]).astype(np.int64) - x0
    ok = (lz >= 0) & (lz < side) & (ly >= 0) & (ly < side) & (lx >= 0) & (lx < side)
    sup = np.zeros((side, side, side), dtype=np.uint8)
    ink = np.zeros((side, side, side), dtype=np.uint8)
    sup[lz[ok], ly[ok], lx[ok]] = 1
    ink_ok = ok & ink_flags
    ink[lz[ink_ok], ly[ink_ok], lx[ink_ok]] = 1
    return sup, ink


def _dl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)


def _read_mesh(mesh_dir: Path) -> tuple[np.ndarray, float]:
    meta = json.loads((mesh_dir / "meta.json").read_text())
    sc = meta["scale"]
    sc = float(sc[0]) if isinstance(sc, list) else float(sc)
    x = tifffile.imread(mesh_dir / "x.tif").astype(np.float64)
    y = tifffile.imread(mesh_dir / "y.tif").astype(np.float64)
    z = tifffile.imread(mesh_dir / "z.tif").astype(np.float64)
    v = (x >= 0) & (y >= 0) & (z >= 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xyz = np.stack([x, y, z], axis=-1)
    xyz[~v] = np.nan
    return xyz, sc



def _sample_zarr_2d(zdir: Path, cy: np.ndarray, cx: np.ndarray) -> np.ndarray:
    """Sample a 2D zarr v3 mask at integer coordinates (cy, cx) in 4096x4096 tiles with low RAM."""
    arr = zarr.open_array(str(zdir), mode="r")
    ch_y, ch_x = 4096, 4096
    out = np.zeros(cy.shape, dtype=bool)
    by = cy // ch_y
    bx = cx // ch_x
    uniq_y = np.unique(by)
    uniq_x = np.unique(bx)
    for iy in uniq_y:
        y0 = int(iy) * ch_y
        y1 = min(y0 + ch_y, arr.shape[0])
        m_y = (by == iy)
        for ix in uniq_x:
            m = m_y & (bx == ix)
            if not np.any(m):
                continue
            x0 = int(ix) * ch_x
            x1 = min(x0 + ch_x, arr.shape[1])
            blk = np.asarray(arr[y0:y1, x0:x1]) > 0
            out[m] = blk[cy[m] - y0, cx[m] - x0]
    return out


def _fetch_ct_chunk_128(vol_url: str, cz: int, cy: int, cx: int, zarr_dtype: str = "|u1") -> np.ndarray:
    """Fetch a single uncompressed 128^3 zarr v2 chunk and return uint8 (128,128,128)."""
    with urllib.request.urlopen(f"{vol_url}/0/{cz}/{cy}/{cx}", timeout=30) as resp:
        raw = resp.read()
    dt = np.dtype(zarr_dtype)
    if dt == np.uint8:
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size != 128 * 128 * 128:
            raise ValueError(f"Unexpected uint8 chunk size {arr.size} at {cz}/{cy}/{cx}")
        return arr.reshape(128, 128, 128).copy()
    if dt == np.uint16 or zarr_dtype in ("<u2", ">u2"):
        arr16 = np.frombuffer(raw, dtype=dt)
        if arr16.size != 128 * 128 * 128:
            raise ValueError(f"Unexpected uint16 chunk size {arr16.size} at {cz}/{cy}/{cx}")
        return (arr16 >> 8).astype(np.uint8).reshape(128, 128, 128).copy()
    raise ValueError(f"Unsupported zarr dtype {zarr_dtype}")


def run_self_test() -> None:
    """Unit test compliance guard, half-cell resample, and 3D voxelization."""
    for blocked in ("PHerc0211", "PHerc1447", "PHercParis4", "PHerc0841"):
        try:
            assert_scroll_allowed(blocked)
            raise AssertionError(f"Expected {blocked} to be blocked!")
        except ValueError:
            pass
    for allowed in ("PHerc0139", "PHerc0814", "PHerc0500P2", "PHerc0009B", "PHerc1667"):
        assert_scroll_allowed(allowed)

    # Half-cell resample preserves center of domain
    g9y, g9x = half_cell_resample_coords(100, 100, 50, 50)
    assert abs(float(g9y.mean()) - 24.5) < 1e-6, g9y.mean()
    assert abs(float(g9x.mean()) - 24.5) < 1e-6, g9x.mean()

    # Voxelization places exact points inside 128^3 cube
    pts = np.array([[130.1, 260.2, 390.4], [131.0, 260.0, 390.0], [999.0, 0.0, 0.0]])
    flags = np.array([True, False, True])
    sup, ink = voxelize_cube_labels(pts, flags, (384, 256, 128), side=128)
    assert int(sup.sum()) == 2 and int(ink.sum()) == 1
    assert sup[6, 4, 2] == 1 and ink[6, 4, 2] == 1
    assert sup[6, 4, 3] == 1 and ink[6, 4, 3] == 0
    print("HARVEST SELF-TEST PASSED")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/harvest_inspect"))
    p.add_argument("--samples-per-scroll", type=int, default=2)
    p.add_argument("--min-sup-pts", type=int, default=25)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old sample .npz files to avoid stale orphans
    for old_npz in samples_dir.glob("*.npz"):
        old_npz.unlink()

    manifest_rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []

    for src in PILOT_SOURCES:
        scroll = src["scroll"]
        assert_scroll_allowed(scroll)
        vol_url = src.get("vol_url", f"{BASE_S3}/{scroll}/volumes/{src['vol_9um']}")
        vmeta = json.loads(urllib.request.urlopen(f"{vol_url}/0/.zarray", timeout=20).read().decode())
        zarr_dtype = vmeta.get("dtype", "|u1")
        scroll_cubes_all = []
        scroll_sup_total = 0
        scroll_ink_total = 0

        for seg, m_hi, m_9, lab_rel in src["segments"]:
            d_hi = args.cache_dir / scroll / seg / "m_hi"
            d_9 = args.cache_dir / scroll / seg / "m_9"
            for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
                _dl(f"{BASE_S3}/{scroll}/segments/{seg}/mesh/{m_hi}/{name}", d_hi / name)
                _dl(f"{BASE_S3}/{scroll}/segments/{seg}/mesh/{m_9}/{name}", d_9 / name)
            xyz_hi, sc_hi = _read_mesh(d_hi)
            xyz_9, _ = _read_mesh(d_9)

            zdirs = {}
            shapes = {}
            for k in ("inklabels", "supervision"):
                zdir = args.cache_dir / scroll / seg / f"{k}.zarr" / "0"
                _dl(f"{BASE_S3}/{scroll}/segments/{seg}/{lab_rel}/{k}.zarr/0/zarr.json", zdir / "zarr.json")
                jm = json.loads((zdir / "zarr.json").read_text())
                ny = (jm["shape"][0] + jm["chunk_grid"]["configuration"]["chunk_shape"][0] - 1) // jm["chunk_grid"]["configuration"]["chunk_shape"][0]
                nx = (jm["shape"][1] + jm["chunk_grid"]["configuration"]["chunk_shape"][1] - 1) // jm["chunk_grid"]["configuration"]["chunk_shape"][1]
                for iy in range(ny):
                    for ix in range(nx):
                        _dl(f"{BASE_S3}/{scroll}/segments/{seg}/{lab_rel}/{k}.zarr/0/c/{iy}/{ix}", zdir / "c" / str(iy) / str(ix))
                zdirs[k] = zdir
                shapes[k] = tuple(jm["shape"])

            H, W = xyz_hi.shape[:2]
            H9, W9 = xyz_9.shape[:2]
            Hc, Wc = shapes["inklabels"]
            iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            cy = np.clip(np.rint(iy / sc_hi).astype(np.int64), 0, Hc - 1)
            cx = np.clip(np.rint(ix / sc_hi).astype(np.int64), 0, Wc - 1)
            g9y, g9x = half_cell_resample_coords(H, W, H9, W9)
            xyz9_on_hi = bilinear(xyz_9, g9y, g9x)

            sup_samp = _sample_zarr_2d(zdirs["supervision"], cy, cx)
            ink_samp = _sample_zarr_2d(zdirs["inklabels"], cy, cx)
            sup_mask = sup_samp & np.isfinite(xyz_hi).all(-1) & np.isfinite(xyz9_on_hi).all(-1)
            ink_mask = ink_samp
            pts9 = xyz9_on_hi[sup_mask]
            ink_f = ink_mask[sup_mask]
            scroll_sup_total += int(len(pts9))
            scroll_ink_total += int(ink_f.sum())
            print(f'  [{scroll}] seg {seg}: sup={len(pts9)} ink={int(ink_f.sum())}', flush=True)

            # Group by native 128^3 zarr chunk coordinates (cz, cy, cx)
            c_zyx = (pts9[:, ::-1] // 128).astype(np.int64)
            uniq_c, inv = np.unique(c_zyx, axis=0, return_inverse=True)
            for idx, (cz, cy_, cx_) in enumerate(uniq_c):
                sel = inv == idx
                n_sup = int(sel.sum())
                if n_sup < args.min_sup_pts:
                    continue
                n_ink = int(ink_f[sel].sum())
                row = {
                    "scroll": scroll,
                    "segment": seg,
                    "voxel_um": src["um_9"],
                    "volume_zarr": src["vol_9um"],
                    "cz": int(cz), "cy": int(cy_), "cx": int(cx_),
                    "z0": int(cz * 128), "y0": int(cy_ * 128), "x0": int(cx_ * 128),
                    "sup_points": n_sup,
                    "ink_points": n_ink,
                    "ink_fraction": round(n_ink / n_sup, 4),
                    "sample_file": "",
                    "sample_sha256": "",
                }
                manifest_rows.append(row)
                scroll_cubes_all.append((row, pts9[sel], ink_f[sel]))

        # Select top balanced sample cubes (0.15 <= ink_fraction <= 0.65, highest sup_points) and download real 128^3 CT
        candidates = [x for x in scroll_cubes_all if 0.15 <= x[0]["ink_fraction"] <= 0.65]
        candidates.sort(key=lambda x: x[0]["sup_points"], reverse=True)
        picked = []
        seen_coords: set[tuple[int, int, int]] = set()
        for item in candidates:
            key = (item[0]["cz"], item[0]["cy"], item[0]["cx"])
            if key in seen_coords:
                continue
            seen_coords.add(key)
            picked.append(item)
            if len(picked) >= args.samples_per_scroll:
                break

        for row, pts_sub, ink_sub in picked:
            ct = _fetch_ct_chunk_128(vol_url, row["cz"], row["cy"], row["cx"], zarr_dtype=zarr_dtype)
            sup_v, ink_v = voxelize_cube_labels(pts_sub, ink_sub, (row["z0"], row["y0"], row["x0"]), side=128)
            fname = f"{scroll}_c{row['cz']}_{row['cy']}_{row['cx']}.npz"
            fpath = samples_dir / fname
            np.savez_compressed(
                fpath,
                ct=ct,
                sup=sup_v,
                ink=ink_v,
                origin_zyx=np.array([row["z0"], row["y0"], row["x0"]], dtype=np.int64),
                voxel_um=np.float32(row["voxel_um"]),
            )
            sha = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16]
            row["sample_file"] = f"data/samples/{fname}"
            row["sample_sha256"] = sha
            print(f"  saved sample {fname} ({fpath.stat().st_size/1e6:.2f} MB) sup_vox={int(sup_v.sum())} ink_vox={int(ink_v.sum())}", flush=True)

        inventory.append({
            "scroll": scroll,
            "voxel_um": src["um_9"],
            "volume_zarr": src["vol_9um"],
            "volume_url": vol_url,
            "volume_dtype": zarr_dtype,
            "volume_shape_zyx": vmeta["shape"],
            "segments": [s[0] for s in src["segments"]],
            "total_supervised_points": scroll_sup_total,
            "total_ink_points": scroll_ink_total,
            "ink_fraction": round(scroll_ink_total / max(scroll_sup_total, 1), 4),
            "cubes_128_count": len(scroll_cubes_all),
            "sample_cubes_included": len(picked),
        })
        print(f"Scroll {scroll}: segs={len(src['segments'])} cubes={len(scroll_cubes_all)} sup_pts={scroll_sup_total} ink_pts={scroll_ink_total}", flush=True)

    # Write manifest.csv and scroll_inventory.json
    csv_path = args.out_dir / "manifest.csv"
    fieldnames = list(manifest_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    inv_path = args.out_dir / "scroll_inventory.json"
    inv_obj = {
        "dataset": "vesuvius-open-3d-ink-9um-v0.2",
        "license_data": "CC-BY-NC-4.0",
        "license_code": "MIT",
        "s3_metadata_snapshot": "metadata/history/20261215T133518Z/metadata.json",
        "s3_samples_audited": 52,
        "excluded_holdout_scrolls": sorted(HOLDOUT_SCROLLS),
        "excluded_other_scrolls": sorted(EXCLUDED_SCROLLS),
        "total_scrolls": len(inventory),
        "total_segments": sum(len(x["segments"]) for x in inventory),
        "total_cubes_128": len(manifest_rows),
        "total_supervised_points": sum(x["total_supervised_points"] for x in inventory),
        "total_ink_points": sum(x["total_ink_points"] for x in inventory),
        "elapsed_s": round(time.time() - t0, 1),
        "scrolls": inventory,
    }
    inv_path.write_text(json.dumps(inv_obj, indent=2))
    print(f"HARVEST COMPLETE: {len(inventory)} scrolls, {inv_obj['total_segments']} segments, {len(manifest_rows)} cubes in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
