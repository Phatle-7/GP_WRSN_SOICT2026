#!/usr/bin/env python3
"""Run TRGP, heuristic baselines (H0-H6), and INMA-based across seeds/scenarios."""

import argparse
import csv
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "bin"
EXT = ".exe" if sys.platform == "win32" else ""
TRGP_BIN = (BIN_DIR / f"trgp{EXT}").resolve()
COMP_BIN = (BIN_DIR / f"comparison{EXT}").resolve()
INMA_BIN = (BIN_DIR / f"inma{EXT}").resolve()

TIMEOUT_GP = {"S": 600, "M": 900, "L": 1800}
TIMEOUT_CMP = 300
TIMEOUT_INMA = {"S": 600, "M": 1200, "L": 2400}

SUMMARY_COLS = [
    "scenario", "size", "dist", "N", "R_C", "instance", "seed",
    "policy", "FND_s", "Dead_Warmup", "Dead_by_T",
    "Avg_Residual_J", "Latency_s", "MC_Eff", "Move_J",
]


def parse_output_csv(path: Path) -> dict:
    data = {}
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "," not in line:
                continue
            k, _, v = line.partition(",")
            k = k.strip()
            v = v.strip().strip('"')
            try:
                if k in ("Network_FND_global", "Total_Dead_by_T", "Dead_Warmup"):
                    data[k] = int(float(v))
                elif k in ("AvgEnergy_End", "Latency_Avg_s", "MC_Efficiency", "MC_Total_Move_J"):
                    data[k] = float(v)
            except ValueError:
                pass
    return data


def parse_comparison_csv(path: Path) -> list:
    rows = []
    if not path.exists():
        return rows
    in_summary = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# Section A"):
                in_summary = True
                continue
            if line.startswith("# Section B"):
                break
            if not in_summary or line.startswith("Policy_ID"):
                continue
            parts = [p.strip().strip('"') for p in
                     re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', line, maxsplit=9)]
            if len(parts) < 9:
                continue
            if parts[0] == "GP_MY":
                continue  # already taken from output_<prefix>.csv
            try:
                rows.append({
                    "policy": parts[1],
                    "FND_s": int(float(parts[2])),
                    "Dead_by_T": int(float(parts[3])),
                    "Dead_Warmup": int(float(parts[4])),
                    "Avg_Residual_J": float(parts[5]),
                    "Latency_s": float(parts[6]),
                    "MC_Eff": float(parts[7]),
                    "Move_J": float(parts[8]),
                })
            except ValueError:
                pass
    return rows


def run_one_scenario(args):
    scen_str, seed, run_dir_str, variant, force = args
    scen_path = Path(scen_str).resolve()
    run_dir = Path(run_dir_str).resolve()
    prefix = scen_path.stem
    parts = prefix.split("_")
    size, dist, n_s, rc, inst = parts[0], parts[1], int(parts[2]), int(parts[3]), int(parts[4])

    out_gp = run_dir / f"output_{prefix}.csv"
    out_cmp = run_dir / f"comparison_{prefix}.csv"
    out_inma = run_dir / f"hybrid_{variant}_{prefix}.csv"

    # Chay truc tiep trong run_dir de tranh race condition giua cac worker
    errors = []
    if force or not (out_gp.exists() and out_gp.stat().st_size > 200):
        r = subprocess.run([str(TRGP_BIN), str(scen_path), str(seed)],
                           cwd=str(run_dir), timeout=TIMEOUT_GP.get(size, 1800),
                           capture_output=True, text=True)
        if r.returncode != 0 or not out_gp.exists():
            errors.append(f"trgp rc={r.returncode}: {r.stderr.strip()}")

    if force or not (out_cmp.exists() and out_cmp.stat().st_size > 200):
        r = subprocess.run([str(COMP_BIN), str(scen_path)],
                           cwd=str(run_dir), timeout=TIMEOUT_CMP,
                           capture_output=True, text=True)
        if r.returncode != 0 or not out_cmp.exists():
            errors.append(f"comparison rc={r.returncode}: {r.stderr.strip()}")

    if force or not (out_inma.exists() and out_inma.stat().st_size > 200):
        r = subprocess.run([str(INMA_BIN), str(scen_path), str(seed), "--variant", variant],
                           cwd=str(run_dir), timeout=TIMEOUT_INMA.get(size, 2400),
                           capture_output=True, text=True)
        if r.returncode != 0 or not out_inma.exists():
            errors.append(f"inma rc={r.returncode}: {r.stderr.strip()}")

    base = [scen_path.name, size, dist, n_s, rc, inst, seed]
    summary_rows = []

    gp = parse_output_csv(out_gp)
    if gp:
        summary_rows.append(base + [
            "GP_Full",
            gp.get("Network_FND_global", -1),
            gp.get("Dead_Warmup", 0),
            gp.get("Total_Dead_by_T", 0),
            gp.get("AvgEnergy_End", -1.0),
            gp.get("Latency_Avg_s", -1.0),
            gp.get("MC_Efficiency", -1.0),
            gp.get("MC_Total_Move_J", -1.0),
        ])

    inma = parse_output_csv(out_inma)
    if inma:
        summary_rows.append(base + [
            "Hybrid_GP1+INMA",
            inma.get("Network_FND_global", -1),
            inma.get("Dead_Warmup", 0),
            inma.get("Total_Dead_by_T", 0),
            inma.get("AvgEnergy_End", -1.0),
            inma.get("Latency_Avg_s", -1.0),
            inma.get("MC_Efficiency", -1.0),
            inma.get("MC_Total_Move_J", -1.0),
        ])

    for h in parse_comparison_csv(out_cmp):
        summary_rows.append(base + [
            h["policy"], h["FND_s"], h["Dead_Warmup"], h["Dead_by_T"],
            h["Avg_Residual_J"], h["Latency_s"], h["MC_Eff"], h["Move_J"],
        ])

    return scen_path.name, summary_rows, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios-dir", type=Path, default=ROOT / "scenarios")
    ap.add_argument("--scenario", type=Path, default=None, help="Run a single scenario file")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="Only run first N scenarios")
    ap.add_argument("--inma-variant", choices=["A", "B"], default="B")
    ap.add_argument("--force", action="store_true", help="Re-run even if CSV exists")
    args = ap.parse_args()

    for b in (TRGP_BIN, COMP_BIN, INMA_BIN):
        if not b.exists():
            sys.exit(f"[ERROR] Missing binary: {b}. Run build.bat / build.sh first.")

    if args.scenario is not None:
        scen_path = args.scenario.resolve()
        if not scen_path.exists():
            sys.exit(f"[ERROR] Scenario not found: {scen_path}")
        scenarios = [scen_path]
    else:
        scenarios = sorted(args.scenarios_dir.resolve().glob("*.txt"))
        if args.limit is not None:
            scenarios = scenarios[:args.limit]
    if not scenarios:
        sys.exit("[ERROR] No scenario files found.")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        run_dir = out_dir / f"run{seed + 1}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        tasks = [(str(s), seed, str(run_dir), args.inma_variant, args.force) for s in scenarios]
        all_rows = []
        t0 = time.time()

        print(f"Seed {seed}: {len(tasks)} scenario(s), {args.workers} worker(s)")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one_scenario, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                name, rows, errs = fut.result()
                all_rows.extend(rows)
                if errs:
                    print(f"  [{idx}/{len(tasks)}] {name} ERRORS: {'; '.join(errs)}", flush=True)
                elif idx % 20 == 0 or idx == len(tasks):
                    print(f"  [{idx}/{len(tasks)}] {name} ({time.time() - t0:.1f}s)", flush=True)

        all_rows.sort(key=lambda r: (r[0], r[7]))
        master_csv = out_dir / f"run{seed + 1}_seed{seed}_master_summary.csv"
        with master_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(SUMMARY_COLS)
            w.writerows(all_rows)
        print(f"Saved {master_csv} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
