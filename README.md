# TRGP for Dynamic Mobile Charging Scheduling in WRSNs (SOICT 2026)

Source code, benchmark instances, and saved 5-seed results for the SOICT 2026 paper:
*"Evolving Charging Rules for Dynamic Mobile Charging Scheduling in Wireless Rechargeable Sensor Networks"* (Le Duc Phat et al.).

The proposed TRGP method jointly evolves two GP expression trees:
- Rule 1 (GP1): assigns an incoming charging request to a feasible mobile charger (MC).
- Rule 2 (GP2): selects the next sensor to serve from the MC's queue.

## Structure

- `src/` - C++17 simulator, TRGP, heuristic baselines (H0-H6), and INMA-based baseline.
  - `Global.h`, `Global.cpp`: parameters and scenario loader.
  - `WRSN_Env.h`, `WRSN_Env.cpp`: routing tree, energy consumption, and MC simulation.
  - `BaselinePolicy.h`, `BaselinePolicy.cpp`: H0 (used for deterministic warm-up and baseline).
  - `GP_Core.h`, `GP_Core.cpp`: dual-tree GP representation, operators, and fitness evaluation.
  - `HeuristicPolicy.h`, `HeuristicPolicy.cpp`: H0-H6 baseline policies.
  - `INMA_Policy.h`, `INMA_Policy.cpp`: INMA charging-order baseline.
  - `main_trgp.cpp`, `main_comparison.cpp`, `main_inma.cpp`: CLI entrypoints.
- `scripts/`
  - `generate_scenarios.py`: regenerates the 675 scenario files in `scenarios/`.
  - `run_benchmark.py`: runs TRGP, H0-H6, and INMA-based across seeds/scenarios in parallel.
  - `analyze_and_plot.py`: reproduces Table 5 (W/D/L, Friedman, Holm-adjusted Wilcoxon) and Figures 2-3.
- `scenarios/` - 675 WRSN scenarios (`{S,M,L}_{Gau,Gam,Uni}_{N}_{R_C}_{inst}.txt`).
- `results/` - saved master CSV summaries for seeds 0-4.
- `build.bat`, `build.sh` - build scripts for Windows (MinGW `g++`) and Linux/macOS (`g++`).

## Requirements

- C++ compiler supporting `-std=c++17` (tested with `g++`).
- Python 3 with `numpy`, `pandas`, and `matplotlib` (for `scripts/analyze_and_plot.py`). No `scipy` required.

## Build

Windows:
```cmd
build.bat
```

Linux / macOS:
```bash
bash build.sh
```

This creates `bin/trgp`, `bin/comparison`, and `bin/inma` (`.exe` on Windows).

## Quick Start

Run a single scenario directly:
```cmd
bin\trgp.exe scenarios\S_Uni_10_30_1.txt 0
bin\comparison.exe scenarios\S_Uni_10_30_1.txt
bin\inma.exe scenarios\S_Uni_10_30_1.txt 0 --variant B
```

Pass `--log-mc` to `trgp` if you also want periodic MC trajectory logs (`MCs_info_<prefix>.csv`).

Or run all three executables on one scenario via the Python wrapper:
```cmd
py scripts\run_benchmark.py --scenario scenarios\S_Uni_10_30_1.txt --seeds 0 --workers 1 --out-dir _test_run
```

## Full Benchmark (675 scenarios x 5 seeds)

```cmd
py scripts\run_benchmark.py --seeds 0 1 2 3 4 --workers 4 --out-dir results
```

Each seed runs in its own folder under `results/run{seed+1}_seed{seed}/` and writes `results/run{seed+1}_seed{seed}_master_summary.csv`. Existing per-scenario CSV files are skipped automatically unless `--force` is passed.

To regenerate the 675 scenarios from scratch:
```cmd
py scripts\generate_scenarios.py --out-dir scenarios
```

## Reproducing Table 5 and Figures 2-3

Using the included `results/` files (no retraining needed):
```cmd
py scripts\analyze_and_plot.py --results-dir results --out-dir figures
```

This prints the Friedman test and Table 5 comparison, and writes `figures/table5_comparison.csv`, `figures/fig2a_dead_by_dist.{png,pdf}`, `figures/fig2b_fnd_by_dist.{png,pdf}`, and `figures/fig3_rc_and_size.{png,pdf}`.

## Implementation Notes

These details reflect the actual code that produced the saved files in `results/`:
- Connectivity threshold in both `generate_scenarios.py` and `WRSN_Env::buildRoutingTree()` is `2 * R_C`.
- `WRSN_Env::communicationRound()` charges each relay for receiving/aggregating direct children plus transmitting one packet of size `PACKAGE_SIZE` bits.
- `GP_Core` uses 12 terminals for GP1 and 15 terminals for GP2 (including `D_DSM`, `SAFETY_RATIO`, queue statistics, `URGENCY`, `ENERGY_DEFICIT`, `LOOKAHEAD_FAILS`, `SLACK`, `QUEUE_SIZE`, and `CHARGE_TIME`).
- Default GP settings are `pop_size=120`, `max_gen=80`, `init_depth=10`, `MAX_TREE_DEPTH=15`, `EARLY_STOP_STALL=8`, `GP_MAX_GEN_HARD=40`, and `RANDOM_IMMIGRANT_RATE=0.15`.
- `WRSN_Env::updateMCs()` reserves a `50.0` J return buffer when checking whether an MC should abort and return to the depot.
- When no sensor depletes within `T = 604800` s, binaries output `FND_s = -1`. In `analyze_and_plot.py`, `FND_s` is averaged directly as stored to match the plots in the paper; keep this in mind if comparing FND across methods with different numbers of zero-death instances.
