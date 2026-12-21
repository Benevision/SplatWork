#!/usr/bin/env python3
"""Milestone 0 quality, speed and memory regression benchmark (ROADMAP.md §4).

Runs fixed scenes through SplatWork's headless CLI (Metal today; worker support extensible),
records held-out PSNR, reopen-PLY parity, LiDAR depth / normal geometry, splat shape indicators
(faint share, needle share), wall time, steps/s, and peak memory footprint into
``tools/eval/baselines.json``.

Usage:
    # Run the fast smoke profile (2,000 steps) and compare against baselines.json:
    python3 tools/eval/bench.py --check --scene room="/path/to/Capture.splatcapture"

    # Record/update baselines.json for this machine:
    python3 tools/eval/bench.py --update-baseline --scene room="/path/to/Capture.splatcapture"

    # Print the committed baselines as a Markdown table (for commit messages):
    python3 tools/eval/bench.py --table

    # Include the low-view holdout split (novel_views.py sector --by low --thin 2):
    python3 tools/eval/bench.py --check --low-split --scene room="/path/to/Capture.splatcapture"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP = REPO_ROOT / "mac" / ".build" / "release" / "SplatStudio"
DEFAULT_BASELINES = Path(__file__).resolve().parent / "baselines.json"

PROFILES = {
    "smoke": {
        "iterations": 2000,
        "maxImageSize": 1600,
        "maxGaussians": 600000,
        "densifyStart": 200,
        "densifyStop": 1500,
        "densifyInterval": 100,
        "evalInterval": 500,
        "progressiveResolution": True,
        "strategy": "mcmc",
        "seed": 42,
    },
    "balanced": {
        "iterations": 15000,
        "maxImageSize": 1400,
        "maxGaussians": 800000,
        "densifyStart": 500,
        "densifyStop": 12000,
        "densifyInterval": 100,
        "evalInterval": 2000,
        "strategy": "mcmc",
        "seed": 42,
    },
    "high": {
        "iterations": 30000,
        "maxImageSize": 1600,
        "maxGaussians": 1500000,
        "densifyStart": 500,
        "densifyStop": 14000,
        "densifyInterval": 100,
        "evalInterval": 2000,
        "strategy": "mcmc",
        "seed": 42,
    },
}


def read_ply_indicators(ply_path: Path) -> dict:
    """Ground-truth-free shape and opacity statistics from a binary little-endian 3DGS PLY (stdlib only)."""
    tmap = {
        "float": ("f", 4), "float32": ("f", 4), "double": ("d", 8),
        "uchar": ("B", 1), "uint8": ("B", 1), "int": ("i", 4), "uint": ("I", 4),
    }
    with open(ply_path, "rb") as f:
        props, n, fmt = [], 0, ""
        while True:
            s = f.readline().decode("ascii", errors="replace").strip()
            if s.startswith("format"):
                fmt = s.split()[1]
            elif s.startswith("element vertex"):
                n = int(s.split()[2])
            elif s.startswith("property"):
                parts = s.split()
                if len(parts) >= 3 and parts[1] != "list":
                    props.append((parts[1], parts[2]))
            elif s == "end_header":
                break
        if fmt != "binary_little_endian":
            raise RuntimeError(f"unsupported PLY format: {fmt}")
        if n == 0:
            return {"splats": 0, "faintShare": 0.0, "needleShare": 0.0, "opacityMean": 0.0}
        offsets = {}
        stride = 0
        for ty, name in props:
            code, sz = tmap[ty]
            offsets[name] = (stride, code)
            stride += sz
        raw = f.read(n * stride)
    s0_off = offsets["scale_0"][0]
    s1_off = offsets["scale_1"][0]
    s2_off = offsets["scale_2"][0]
    op_off = offsets["opacity"][0]
    faint = 0
    needles = 0
    op_sum = 0.0
    unpack_f = struct.Struct("<f").unpack_from
    log5 = math.log(5.0)
    for i in range(n):
        base = i * stride
        a0 = unpack_f(raw, base + s0_off)[0]
        a1 = unpack_f(raw, base + s1_off)[0]
        a2 = unpack_f(raw, base + s2_off)[0]
        # Sort 3 log-scales without allocating a list.
        if a0 > a1:
            a0, a1 = a1, a0
        if a1 > a2:
            a1, a2 = a2, a1
        if a0 > a1:
            a0, a1 = a1, a0
        if (a2 - a1) > log5:
            needles += 1
        op_l = unpack_f(raw, base + op_off)[0]
        o = 1.0 / (1.0 + math.exp(-op_l)) if op_l > -60.0 else 0.0
        op_sum += o
        if o < 0.05:
            faint += 1
    return {
        "splats": n,
        "faintShare": round(faint / n, 4),
        "needleShare": round(needles / n, 4),
        "opacityMean": round(op_sum / n, 4),
    }


def prepare_capture_symlink(bundle: Path, out: Path, low_holdout_frac: float = 0.0, thin: int = 1) -> Path:
    """Creates a zero-copy symlinked PreparedDataset from a `.splatcapture` bundle."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("images", "depth", "points.ply"):
        src = bundle / name
        if not src.exists():
            continue
        dst = out / ("points3d.ply" if name == "points.ply" else name)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src, dst)

    m = json.loads((bundle / "manifest.json").read_text())
    iw_def, ih_def = m.get("imageWidth", 4032), m.get("imageHeight", 3024)
    dw_def, dh_def = m.get("depthWidth", 256), m.get("depthHeight", 192)
    cams, centers = [], []
    for i, f in enumerate(m["frames"]):
        if f.get("trackingState") and f["trackingState"] != "normal":
            continue
        c2w_col = f["cameraToWorld"]
        mat = [[c2w_col[c * 4 + r] for c in range(4)] for r in range(4)]
        for r in range(4):
            mat[r][1] = -mat[r][1]
            mat[r][2] = -mat[r][2]
        fx, fy, cx, cy = f["intrinsics"]
        cam = {
            "id": i,
            "image": f["image"],
            "width": f.get("imageWidth") or iw_def,
            "height": f.get("imageHeight") or ih_def,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "cameraToWorld": mat,
            "holdout": (i % 8 == 4),
        }
        if f.get("depth"):
            cam["depth"] = f["depth"]
            cam["depthWidth"] = f.get("depthWidth") or dw_def
            cam["depthHeight"] = f.get("depthHeight") or dh_def
        if f.get("exposureDuration") and f["exposureDuration"] > 0:
            cam["exposure"] = f["exposureDuration"] * (f.get("iso") or 100.0) / 100.0
        cams.append(cam)
        centers.append((mat[0][3], mat[1][3], mat[2][3]))

    if low_holdout_frac > 0 and cams:
        # Hold out the lowest fraction by Y (ARKit gravityUp = +Y). With thin > 1, hold out every thin-th low camera.
        k = max(1, round(low_holdout_frac * len(cams)))
        low_idx = sorted(range(len(cams)), key=lambda i: centers[i][1])[:k]
        for rank, idx in enumerate(low_idx):
            if rank % max(1, thin) == 0:
                cams[idx]["holdout"] = True

    mx = sum(c[0] for c in centers) / len(centers)
    my = sum(c[1] for c in centers) / len(centers)
    mz = sum(c[2] for c in centers) / len(centers)
    extent = max(math.dist(c, (mx, my, mz)) for c in centers) * 1.1
    ds = {
        "format": "splatdataset",
        "version": 1,
        "convention": "opencv",
        "sceneCenter": [mx, my, mz],
        "sceneExtent": extent,
        "upVector": [0, 1, 0],
        "gravityUp": [0, 1, 0],
        "points": "points3d.ply" if (out / "points3d.ply").exists() else None,
        "cameras": cams,
    }
    (out / "dataset.json").write_text(json.dumps(ds))
    return out


def resolve_dataset(src: Path, work_dir: Path, split: str) -> Path:
    if (src / "manifest.json").exists():
        if split == "low":
            return prepare_capture_symlink(src, work_dir / "ds_low", low_holdout_frac=0.15, thin=2)
        return prepare_capture_symlink(src, work_dir / "ds_ord")
    if (src / "dataset.json").exists():
        if split == "ordinary":
            return src
        # Copy manifest only, symlink entries, mark low cameras holdout.
        out = work_dir / "ds_low"
        out.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if p.name != "dataset.json":
                dst = out / p.name
                if not dst.exists():
                    os.symlink(p, dst)
        ds = json.loads((src / "dataset.json").read_text())
        cams = ds["cameras"]
        up = ds.get("gravityUp") or ds.get("upVector") or [0, 1, 0]
        un = max(math.sqrt(sum(u * u for u in up)), 1e-6)
        up = [u / un for u in up]
        heights = [
            c["cameraToWorld"][0][3] * up[0] + c["cameraToWorld"][1][3] * up[1] + c["cameraToWorld"][2][3] * up[2]
            for c in cams
        ]
        k = max(1, round(0.15 * len(cams)))
        for rank, idx in enumerate(sorted(range(len(cams)), key=lambda i: heights[i])[:k]):
            if rank % 2 == 0:
                cams[idx]["holdout"] = True
        (out / "dataset.json").write_text(json.dumps(ds))
        return out
    raise RuntimeError(f"not a .splatcapture or prepared dataset: {src}")


def run_one(app: Path, scene_name: str, scene_src: Path, profile: str, cfg: dict, split: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"splatbench_{scene_name}_") as td:
        work = Path(td)
        ds_dir = resolve_dataset(scene_src, work, split)
        cfg_path = work / "cfg.json"
        cfg_path.write_text(json.dumps(cfg))
        ply_path = work / "out.ply"

        env = os.environ.copy()
        env["SPLAT_TRAIN_MEMLOG"] = "1"
        t0 = time.monotonic()
        p = subprocess.run(
            [str(app), "--train", str(ds_dir), "--config", str(cfg_path), "--out", str(ply_path)],
            capture_output=True, text=True, env=env,
        )
        wall = time.monotonic() - t0
        out_all = p.stdout + "\n" + p.stderr
        if p.returncode != 0:
            raise RuntimeError(f"train failed ({p.returncode}) for {scene_name}/{split}:\n{out_all[-1500:]}")

        # Parse train output: peak footprint, peak GPU, final eval PSNR, steps/s
        footprints = [float(x) for x in re.findall(r"footprint\s+([0-9.]+)\s+MB", out_all)]
        gpu_m = re.search(r"peak GPU allocated\s+([0-9.]+)\s+MB", out_all)
        its_m = re.findall(r"([0-9.]+)\s+it/s", out_all)
        eval_ms = re.findall(r"eval\s+([0-9.]+)", out_all)
        train_eval_psnr = float(eval_ms[-1]) if eval_ms else None

        # Independent reopen evaluation + LiDAR geometry check
        ev = subprocess.run(
            [str(app), "--eval", str(ply_path), "--dataset", str(ds_dir), "--max-size", str(cfg["maxImageSize"]), "--geometry"],
            capture_output=True, text=True,
        )
        ev_out = ev.stdout + "\n" + ev.stderr
        if ev.returncode != 0:
            raise RuntimeError(f"eval failed ({ev.returncode}):\n{ev_out[-1000:]}")

        m_psnr = re.search(r"held-out PSNR\s+([0-9.]+)\s+dB\s+over\s+(\d+)\s+views", ev_out)
        reopen_psnr = float(m_psnr.group(1)) if m_psnr else None
        eval_views = int(m_psnr.group(2)) if m_psnr else 0
        m_geo = re.search(r"depth AbsRel\s+([0-9.]+),\s+within 5 %\s+([0-9.]+)\s+%,\s+normal error mean\s+([0-9.]+).*median\s+([0-9.]+)", ev_out)

        ind = read_ply_indicators(ply_path)
        rec = {
            "scene": scene_name,
            "profile": profile,
            "split": split,
            "trainer": "metal",
            "host": platform.machine(),
            "psnr": reopen_psnr,
            "trainEvalPsnr": train_eval_psnr,
            "reopenDelta": round(abs(reopen_psnr - train_eval_psnr), 3) if (reopen_psnr and train_eval_psnr) else None,
            "evalViews": eval_views,
            "depthAbsRel": float(m_geo.group(1)) if m_geo else None,
            "depthWithin5": float(m_geo.group(2)) if m_geo else None,
            "normalMeanDeg": float(m_geo.group(3)) if m_geo else None,
            "normalMedianDeg": float(m_geo.group(4)) if m_geo else None,
            "splats": ind["splats"],
            "faintShare": ind["faintShare"],
            "needleShare": ind["needleShare"],
            "opacityMean": ind["opacityMean"],
            "trainSeconds": round(wall, 1),
            "stepsPerSecond": float(its_m[-1]) if its_m else round(cfg["iterations"] / max(wall, 1e-3), 1),
            "peakFootprintMB": round(max(footprints), 1) if footprints else None,
            "peakGpuMB": float(gpu_m.group(1)) if gpu_m else None,
        }
        return rec


def print_table(records: list[dict]) -> None:
    hdr = "| Scene | Profile | Split | PSNR | Reopen Δ | Depth AbsRel | Within 5% | Normal med | Splats | Faint | Needles | Time | Peak RAM |"
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(hdr)
    print(sep)
    for r in records:
        psnr = f"{r['psnr']:.2f}" if r.get("psnr") is not None else "—"
        rd = f"{r['reopenDelta']:.2f}" if r.get("reopenDelta") is not None else "—"
        da = f"{r['depthAbsRel']:.4f}" if r.get("depthAbsRel") is not None else "—"
        d5 = f"{r['depthWithin5']:.1f}%" if r.get("depthWithin5") is not None else "—"
        nm = f"{r['normalMedianDeg']:.1f}°" if r.get("normalMedianDeg") is not None else "—"
        ram = f"{r['peakFootprintMB']:.0f} MB" if r.get("peakFootprintMB") is not None else "—"
        print(f"| {r['scene']} | {r['profile']} | {r['split']} | {psnr} | {rd} | {da} | {d5} | {nm} | "
              f"{r['splats']:,} | {100*r['faintShare']:.1f}% | {100*r['needleShare']:.1f}% | {r['trainSeconds']:.0f}s | {ram} |")


def check_against_baselines(current: list[dict], baseline_path: Path, max_psnr_drop: float, max_time_rise: float) -> int:
    if not baseline_path.exists():
        print(f"ERROR: baseline file not found: {baseline_path}", file=sys.stderr)
        return 2
    base_data = json.loads(baseline_path.read_text())
    by_key = {(r["scene"], r["profile"], r["split"], r["trainer"]): r for r in base_data.get("runs", [])}
    failures = []
    for r in current:
        key = (r["scene"], r["profile"], r["split"], r["trainer"])
        b = by_key.get(key)
        if b is None:
            print(f"WARN: no baseline entry for {key}")
            continue
        if r["psnr"] is not None and b.get("psnr") is not None:
            drop = b["psnr"] - r["psnr"]
            if drop > max_psnr_drop:
                failures.append(f"{key}: PSNR dropped {drop:.2f} dB ({b['psnr']:.2f} -> {r['psnr']:.2f}, limit {max_psnr_drop:.2f})")
        if r.get("reopenDelta") is not None and r["reopenDelta"] > 0.15:
            failures.append(f"{key}: reopen PLY mismatch {r['reopenDelta']:.2f} dB (> 0.15 dB)")
        if b.get("trainSeconds") and r["trainSeconds"] > b["trainSeconds"] * (1.0 + max_time_rise):
            pct = 100.0 * (r["trainSeconds"] / b["trainSeconds"] - 1.0)
            failures.append(f"{key}: time rose +{pct:.1f}% ({b['trainSeconds']:.1f}s -> {r['trainSeconds']:.1f}s, limit +{100*max_time_rise:.0f}%)")
    if failures:
        print("\nREGRESSION CHECK FAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nREGRESSION CHECK PASSED.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SplatWork Milestone 0 benchmark suite")
    ap.add_argument("--app", type=Path, default=DEFAULT_APP, help="Path to SplatStudio CLI binary")
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES, help="Path to baselines.json")
    ap.add_argument("--scene", action="append", default=[], help="name=path to .splatcapture or dataset dir (repeatable)")
    ap.add_argument("--profile", choices=sorted(PROFILES.keys()), default="smoke", help="Training config profile")
    ap.add_argument("--config", type=Path, help="Optional JSON overrides merged onto the profile")
    ap.add_argument("--low-split", action="store_true", help="Also run the low-view band holdout split")
    ap.add_argument("--check", action="store_true", help="Fail if PSNR drops >0.3 dB or time rises >10%% vs baselines.json")
    ap.add_argument("--max-psnr-drop", type=float, default=0.3)
    ap.add_argument("--max-time-rise", type=float, default=0.10)
    ap.add_argument("--update-baseline", action="store_true", help="Write/merge results into baselines.json")
    ap.add_argument("--table", action="store_true", help="Print baselines.json as a Markdown table and exit")
    args = ap.parse_args()

    if args.table:
        if not args.baselines.exists():
            print(f"No baselines file at {args.baselines}", file=sys.stderr)
            return 1
        print_table(json.loads(args.baselines.read_text()).get("runs", []))
        return 0

    if not args.scene:
        print("Pass at least one --scene name=/path/to/capture", file=sys.stderr)
        return 2
    if not args.app.exists():
        print(f"SplatStudio binary not found at {args.app}", file=sys.stderr)
        return 2

    cfg = dict(PROFILES[args.profile])
    if args.config:
        cfg.update(json.loads(args.config.read_text()))

    splits = ["ordinary", "low"] if args.low_split else ["ordinary"]
    results = []
    for item in args.scene:
        if "=" not in item:
            print(f"Invalid --scene '{item}' (expected name=path)", file=sys.stderr)
            return 2
        name, raw_path = item.split("=", 1)
        src = Path(raw_path).expanduser().resolve()
        for split in splits:
            print(f"Running {name} ({args.profile}, {split})...", flush=True)
            rec = run_one(args.app, name, src, args.profile, cfg, split)
            results.append(rec)

    print()
    print_table(results)

    if args.update_baseline:
        existing = json.loads(args.baselines.read_text()) if args.baselines.exists() else {"version": 1, "runs": []}
        by_key = {(r["scene"], r["profile"], r["split"], r["trainer"]): r for r in existing.get("runs", [])}
        for r in results:
            by_key[(r["scene"], r["profile"], r["split"], r["trainer"])] = r
        merged = {"version": 1, "updatedAt": time.strftime("%Y-%m-%d"), "runs": list(by_key.values())}
        args.baselines.write_text(json.dumps(merged, indent=2) + "\n")
        print(f"\nUpdated {args.baselines}")

    if args.check:
        return check_against_baselines(results, args.baselines, args.max_psnr_drop, args.max_time_rise)
    return 0


if __name__ == "__main__":
    sys.exit(main())
