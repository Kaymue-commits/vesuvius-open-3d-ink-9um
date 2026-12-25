#!/usr/bin/env python3
"""End-to-end verification suite for vesuvius-open-3d-ink-9um.

Checks:
1. scripts/harvest_9um_3d_labels.py --self-test passes
2. scripts/eval_ink3d.py --self-test passes
3. Zero holdout/excluded scrolls appear in data/manifest.csv or data/scroll_inventory.json
4. All sample .npz files exist (no stale orphans), have shape (128,128,128), valid masks (ink <= sup), and match SHA-256 in manifest.csv
5. Comparison figures exist and are valid PNGs
6. Key quantitative numbers in README.md match data/scroll_inventory.json and results/*.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = {
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268",
    "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
    "PHerc1218", "PHerc1447", "PHerc1545", "PHercParis4", "PHerc0841",
}


def check_sheet3d(root, script_rel, fig_dir, diag_rel):
    """v0.5.0: 3D-normal auto-orienting unwrapper smoke test, figures, diagnostic numbers."""
    import ast
    script = root / script_rel
    assert script.is_file(), f"Missing {script_rel}"
    src = script.read_text()
    forbidden = {"trimesh", "open3d", "pymeshlab", "vtk", "pyvista", "tifxyz"}
    for node in ast.walk(ast.parse(src)):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        for nm in names:
            assert nm.split(".")[0].lower() not in forbidden, f"mesh dependency imported: {nm}"
    assert "/disk/" not in src, "machine-local absolute path left in unwrapper"
    r = subprocess.run([sys.executable, str(script), "--smoke-test"], capture_output=True, text=True,
                       env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "SMOKE_TEST_PASS" in r.stdout, f"smoke test failed:\n{r.stdout}\n{r.stderr}"
    for line in r.stdout.splitlines():
        if line.startswith("[SMOKE OK]"):
            print(f"[OK] {line}")
    print(f"[OK] {script_rel} --smoke-test: SMOKE_TEST_PASS")
    h = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert h.returncode == 0 and "--umbilicus" in h.stdout and "--out-dir" in h.stdout
    print(f"[OK] {script_rel} --help lists CLI arguments")

    figs = ("PHerc0800_peak4_methodA.png", "PHerc0125_peak2_methodA.png",
            "PHerc0268_modeXY_peak1.png", "PHerc0813_modeZS_peak1.png")
    readme = (root / "README.md").read_text()
    for f in figs:
        fp = root / fig_dir / f
        raw = fp.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 50_000, f"Invalid PNG {fp}"
        assert f"{fig_dir}/{f}" in readme, f"README.md does not embed {fig_dir}/{f}"
    print(f"[OK] 4 single-sheet figures present, valid PNGs, embedded in README.md")

    d = json.loads((root / diag_rel).read_text())
    stds = {c["name"].split()[0].split("_")[0]: c["std_nz"] for c in d["ct_stats"]}
    expect = {"PHerc0841": 44.2, "PHerc0800": 28.01, "PHerc0125": 34.29, "PHerc0268": 29.42, "PHerc0813": 40.64}
    for k, v in expect.items():
        assert abs(stds[k] - v) < 1e-6, f"{k} std_nz {stds[k]} != {v}"
        assert f"{v:.2f}" in readme, f"README.md missing std {v:.2f} for {k}"
    for sid, rp98, pct in (("PHerc0800", 3868.8, 13.2), ("PHerc0125", 3177.7, 16.1), ("PHerc0813", 2950.3, 17.4)):
        o = d["outer_rois"][sid]
        assert abs(o["r_p98"] - rp98) < 1e-6 and abs(o["prev_roi_halfwidth_pct_of_rp98"] - pct) < 1e-6
        assert f"{rp98:.1f}" in readme and f"{pct:.1f}%" in readme, f"README.md missing radius numbers for {sid}"
    print(f"[OK] {diag_rel}: CT std and radius numbers match README.md")


def main() -> None:
    py = sys.executable
    # 1 & 2: Unit tests
    for script in ("scripts/harvest_9um_3d_labels.py", "scripts/eval_ink3d.py"):
        r = subprocess.run([py, str(ROOT / script), "--self-test"], capture_output=True, text=True)
        assert r.returncode == 0, f"{script} --self-test failed:\n{r.stdout}\n{r.stderr}"
        print(f"[OK] {script} --self-test: {r.stdout.strip()}")

    # 3: Holdout check & manifest consistency
    inv = json.loads((ROOT / "data/scroll_inventory.json").read_text())
    scrolls_in_inv = {s["scroll"] for s in inv["scrolls"]}
    assert not (scrolls_in_inv & HOLDOUT), f"Holdout scroll leaked into inventory: {scrolls_in_inv & HOLDOUT}"

    with open(ROOT / "data/manifest.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == inv["total_cubes_128"], f"Manifest row count {len(rows)} != {inv['total_cubes_128']}"
    scrolls_in_csv = {r["scroll"] for r in rows}
    assert not (scrolls_in_csv & HOLDOUT), f"Holdout scroll leaked into manifest.csv: {scrolls_in_csv & HOLDOUT}"
    assert scrolls_in_csv == scrolls_in_inv, f"Scroll mismatch: csv={scrolls_in_csv} vs inv={scrolls_in_inv}"
    print(f"[OK] Compliance check: 0 holdout/excluded scrolls across {len(scrolls_in_csv)} scrolls, {inv.get('total_segments', '?')} segments, {len(rows)} cubes")

    # 4: Sample .npz integrity, SHA-256, and zero stale orphans
    sample_rows = [r for r in rows if r["sample_file"]]
    assert len(sample_rows) >= 10, f"Expected >=10 sample cubes (2 per scroll across 5 scrolls), got {len(sample_rows)}"
    expected_files = {Path(r["sample_file"]).name for r in sample_rows}
    actual_files = {p.name for p in (ROOT / "data/samples").glob("*.npz")}
    assert expected_files == actual_files, f"Sample file mismatch: expected={expected_files}, actual={actual_files}"
    for r in sample_rows:
        p = ROOT / r["sample_file"]
        assert p.is_file(), f"Missing sample file {p}"
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        assert sha == r["sample_sha256"], f"SHA mismatch for {p}: {sha} != {r['sample_sha256']}"
        d = np.load(p)
        assert d["ct"].shape == (128, 128, 128) and d["ct"].dtype == np.uint8
        assert d["sup"].shape == (128, 128, 128) and d["ink"].shape == (128, 128, 128)
        assert np.all(d["ink"] <= d["sup"]), f"ink > sup in {p}"
        assert int(d["sup"].sum()) > 0 and int(d["ink"].sum()) > 0
    print(f"[OK] Sample cubes verified: {len(sample_rows)} .npz files passed shape/mask/SHA-256/no-orphan checks")

    # 5: Comparison figures exist and have valid PNG signature
    for fig_rel in ("figures/dataset_5scrolls_ct_vs_labels.png", "figures/benchmark_0841_methods_comparison.png"):
        fp = ROOT / fig_rel
        assert fp.is_file(), f"Missing comparison figure {fp}"
        raw = fp.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 20_000, f"Invalid PNG {fp} ({len(raw)} bytes)"
        print(f"[OK] Figure verified: {fig_rel} ({len(raw)/1024:.1f} KB)")

    # 6: README number consistency
    readme = (ROOT / "README.md").read_text()
    for token in (f"{inv['total_cubes_128']:,}", f"{inv['total_supervised_points']:,}", f"{inv['total_ink_points']:,}"):
        assert token in readme, f"README.md missing verified count {token} from scroll_inventory.json"

    for res_file in sorted((ROOT / "results").glob("g0_*.json")):
        jd = json.loads(res_file.read_text())
        pt_auc = f"{jd['mean_over_segments']['point_auc']:.4f}"
        bm_auc = f"{jd['mean_over_segments']['band_max_auc']:.4f}"
        assert pt_auc in readme and bm_auc in readme, f"README.md missing {res_file.name} numbers ({pt_auc}, {bm_auc})"
        print(f"[OK] README.md matches {res_file.name}: point_auc={pt_auc}, band_max_auc={bm_auc}")

    # 7: v0.5.0 3D-normal auto-orienting single-sheet unwrapper
    check_sheet3d(ROOT, "pure_ct_umbilicus_v2/unwrap_local_sheet_3d.py",
                  "pure_ct_umbilicus_v2/assets", "results/diag_root_cause_and_outer_rois.json")

    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
