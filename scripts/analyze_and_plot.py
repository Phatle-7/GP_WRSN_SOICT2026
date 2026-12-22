#!/usr/bin/env python3
"""Reproduce Table 5 (W/D/L + Friedman + Wilcoxon/Holm) and Figures 2-3."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

POLICIES = [
    ("GP_Full", "TRGP"),
    ("H0_BaselinePolicy", "H0"),
    ("H1_MC_TRAVEL+WAIT_TIME", "H1"),
    ("H2_MC_ENERGY+SENSOR_COST", "H2"),
    ("H3_MC_WORKLOAD+NEIGHBOR_RC", "H3"),
    ("H4_SAFETY_MARGIN+WAIT_TIME", "H4"),
    ("H5_MC_COST+DISTANCE_AWAY", "H5"),
    ("H6_MC_MAX_RANGE+DIST_DEPOT", "H6"),
    ("Hybrid_GP1+INMA", "INMA-based"),
]

PLOT_POLICIES = [
    ("GP_Full", "TRGP"),
    ("Hybrid_GP1+INMA", "INMA-based"),
    ("H5_MC_COST+DISTANCE_AWAY", "H5"),
    ("H0_BaselinePolicy", "H0"),
]

DIST_LABELS = [("Gam", "Gamma"), ("Gau", "Gaussian"), ("Uni", "Uniform")]
SIZE_LABELS = [("S", "Small"), ("M", "Medium"), ("L", "Large")]


def chi2_sf_even(x: float, df: int) -> float:
    """Exact survival function P(chi2_df >= x) for even df."""
    if x <= 0.0:
        return 1.0
    m = df // 2
    half_x = x / 2.0
    term = 1.0
    total = 1.0
    for j in range(1, m):
        term *= half_x / j
        total += term
    return math.exp(-half_x) * total


def friedman_test(piv: pd.DataFrame):
    n, k = piv.shape
    ranks = piv.rank(axis=1, method="average").values
    r_sums = ranks.sum(axis=0)
    tie_sum = 0.0
    for row in piv.values:
        _, counts = np.unique(row, return_counts=True)
        tie_sum += float(np.sum(counts ** 3 - counts))
    corr = 1.0 - tie_sum / (n * k * (k * k - 1))
    chi2 = (12.0 / (n * k * (k + 1)) * float(np.sum(r_sums ** 2)) - 3.0 * n * (k + 1)) / corr
    p = chi2_sf_even(chi2, k - 1) if (k - 1) % 2 == 0 else float("nan")
    return chi2, p


def wilcoxon_signed_rank(x, y):
    """Two-sided Wilcoxon signed-rank test (normal approx with tie correction).
    Returns (p_value, rank_biserial_r) where positive r favors x < y.
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0.0]
    m = len(d)
    if m == 0:
        return 1.0, 0.0
    abs_d = np.abs(d)
    ranks = pd.Series(abs_d).rank(method="average").values
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    r_rb = (w_minus - w_plus) / (w_plus + w_minus)
    stat = min(w_plus, w_minus)
    mean = m * (m + 1) / 4.0
    _, counts = np.unique(abs_d, return_counts=True)
    var = m * (m + 1) * (2 * m + 1) / 24.0 - float(np.sum(counts ** 3 - counts)) / 48.0
    if var <= 0.0:
        return 1.0, r_rb
    z = (stat - mean) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return p, r_rb


def holm_adjust(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for i, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - i))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def load_results(results_dir: Path) -> pd.DataFrame:
    files = sorted(results_dir.glob("run*_seed*_master_summary.csv"))
    if not files:
        raise FileNotFoundError(f"No run*_seed*_master_summary.csv found in {results_dir}")
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def compute_table5(inst_dead: pd.DataFrame, out_dir: Path):
    chi2, p_fried = friedman_test(inst_dead[[p for p, _ in POLICIES]])
    print(f"Friedman test: chi2 = {chi2:.3f}, p = {p_fried:.3e}")

    gp = inst_dead["GP_Full"].values
    rows = []
    raw_p = []
    for pol, label in POLICIES[1:]:
        opp = inst_dead[pol].values
        diff = gp - opp
        w = int(np.sum(diff < -1e-12))
        d = int(np.sum(np.abs(diff) <= 1e-12))
        l = int(np.sum(diff > 1e-12))
        n = len(diff)
        p, r_rb = wilcoxon_signed_rank(gp, opp)
        raw_p.append(p)
        rows.append({
            "Method": label,
            "Win_pct": 100.0 * w / n,
            "Draw_pct": 100.0 * d / n,
            "Loss_pct": 100.0 * l / n,
            "W": w, "D": d, "L": l,
            "r_rb": r_rb,
        })

    adj_p = holm_adjust(raw_p)
    for row, p_h in zip(rows, adj_p):
        row["p_Holm"] = p_h

    t5 = pd.DataFrame(rows)
    t5.to_csv(out_dir / "table5_comparison.csv", index=False)

    print(f"\n{'Method':<12} {'Win%':>7} {'Draw%':>7} {'Loss%':>7} {'W/D/L':>12} {'p_Holm':>12} {'r_rb':>7}")
    print("-" * 70)
    for _, r in t5.iterrows():
        wdl = f"{int(r['W'])}/{int(r['D'])}/{int(r['L'])}"
        print(f"{r['Method']:<12} {r['Win_pct']:>7.2f} {r['Draw_pct']:>7.2f} {r['Loss_pct']:>7.2f} "
              f"{wdl:>12} {r['p_Holm']:>12.2e} {r['r_rb']:>7.3f}")


def plot_fig2(inst_df: pd.DataFrame, out_dir: Path):
    for metric, ylabel, stem in [
        ("Dead_by_T", "Dead sensors by T", "fig2a_dead_by_dist"),
        ("FND_s", "First node death (s)", "fig2b_fnd_by_dist"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
        for ax, (code, label) in zip(axes, DIST_LABELS):
            sub = inst_df[inst_df["dist"] == code]
            for pol, pol_label in PLOT_POLICIES:
                grp = sub[sub["policy"] == pol].groupby("R_C")[metric].mean().sort_index()
                ax.plot(grp.index, grp.values, marker="o", linewidth=1.6, markersize=4, label=pol_label)
            ax.set_title(label)
            ax.set_xlabel(r"$R_C$")
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(PLOT_POLICIES),
                   frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_fig3(inst_df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    size_order = [s for s, _ in SIZE_LABELS]
    size_names = [lbl for _, lbl in SIZE_LABELS]

    for col, (metric, ylabel) in enumerate([
        ("Dead_by_T", "Dead sensors by T"),
        ("FND_s", "First node death (s)"),
    ]):
        ax_rc = axes[0, col]
        ax_sz = axes[1, col]
        for pol, pol_label in PLOT_POLICIES:
            sub = inst_df[inst_df["policy"] == pol]
            by_rc = sub.groupby("R_C")[metric].mean().sort_index()
            ax_rc.plot(by_rc.index, by_rc.values, marker="o", linewidth=1.6, markersize=4, label=pol_label)

            by_sz = sub.groupby("size")[metric].mean().reindex(size_order)
            ax_sz.plot(range(len(size_order)), by_sz.values, marker="o", linewidth=1.6, markersize=4, label=pol_label)

        ax_rc.set_xlabel(r"Communication range $R_C$ (m)")
        ax_rc.set_ylabel(ylabel)
        ax_rc.set_xticks(sorted(inst_df["R_C"].unique()))
        ax_rc.grid(True, alpha=0.25)

        ax_sz.set_xlabel("Network size")
        ax_sz.set_ylabel(ylabel)
        ax_sz.set_xticks(range(len(size_order)))
        ax_sz.set_xticklabels(size_names)
        ax_sz.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(PLOT_POLICIES),
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "fig3_rc_and_size.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig3_rc_and_size.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.results_dir)
    # Average over the 5 independent seeds per (scenario, policy).
    # Note: FND_s == -1 (no depletion within T) is averaged directly to match the paper plots.
    inst_df = (
        df.groupby(["scenario", "size", "dist", "N", "R_C", "policy"], as_index=False)[["Dead_by_T", "FND_s"]]
        .mean()
    )
    inst_dead = inst_df.pivot(index="scenario", columns="policy", values="Dead_by_T")

    compute_table5(inst_dead, args.out_dir)
    plot_fig2(inst_df, args.out_dir)
    plot_fig3(inst_df, args.out_dir)
    print(f"\nSaved Table 5 CSV and Figures 2-3 to {args.out_dir}")


if __name__ == "__main__":
    main()
