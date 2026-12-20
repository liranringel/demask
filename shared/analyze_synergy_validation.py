"""
Analyze synergy validation results and optionally generate plots.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ==============================================================================
# Academic Figure Configuration
# ==============================================================================

# Figure dimensions (inches) - double-column width
FIG_WIDTH = 7.0
FIG_HEIGHT = 4.0
FIG_SIZE = (FIG_WIDTH, FIG_HEIGHT)
FIG_SIZE_WIDE = (FIG_WIDTH, 4.5)

# Font sizes (points) - readable at print size
FONT_SIZE_BASE = 10
FONT_SIZE_LABEL = 11
FONT_SIZE_TITLE = 12
FONT_SIZE_LEGEND = 9
FONT_SIZE_TICK = 9

# Line widths
LINE_WIDTH = 1.5
LINE_WIDTH_THIN = 1.0
LINE_WIDTH_REFERENCE = 1.0

# Output settings
DPI = 300

# Line styles for multi-line plots (grayscale compatibility)
LINE_STYLES = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]


def _setup_academic_style():
    """Configure matplotlib rcParams for publication-quality figures."""
    import matplotlib.pyplot as plt
    
    plt.rcParams.update({
        # Font settings
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': FONT_SIZE_BASE,
        'axes.titlesize': FONT_SIZE_TITLE,
        'axes.labelsize': FONT_SIZE_LABEL,
        'xtick.labelsize': FONT_SIZE_TICK,
        'ytick.labelsize': FONT_SIZE_TICK,
        'legend.fontsize': FONT_SIZE_LEGEND,
        
        # Line settings
        'lines.linewidth': LINE_WIDTH,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.5,
        
        # Figure settings
        'figure.dpi': 100,
        'savefig.dpi': DPI,
        'figure.figsize': FIG_SIZE,
        
        # Remove top/right spines by default
        'axes.spines.top': False,
        'axes.spines.right': False,
        
        # Grid
        'axes.grid': False,
        'grid.alpha': 0.3,
        
        # Legend
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',
        
        # Tight layout
        'figure.autolayout': False,
    })


def _get_colors():
    """Return colorblind-safe color palette."""
    import seaborn as sns
    return sns.color_palette("colorblind")


def _save_figure(fig, base_path: str, close: bool = True):
    """Save figure as both PNG (300 DPI) and PDF (vector)."""
    import matplotlib.pyplot as plt
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(base_path) if os.path.dirname(base_path) else '.', exist_ok=True)
    
    # Save PNG
    fig.savefig(f"{base_path}.png", dpi=DPI, bbox_inches='tight', facecolor='white', edgecolor='none')
    # Save PDF (vector)
    fig.savefig(f"{base_path}.pdf", bbox_inches='tight', facecolor='white', edgecolor='none')
    
    if close:
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze synergy validation results")
    parser.add_argument("--input", type=str, nargs="+", required=True,
                        help="Input parquet file(s)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory to write summary and plots")
    parser.add_argument("--eps", type=float, default=1e-3,
                        help="Epsilon for ratio computation")
    parser.add_argument("--violation-eps", type=float, default=1e-3,
                        help="Tolerance for LHS > RHS violations")
    parser.add_argument("--rhs-min", type=float, default=1e-4,
                        help="Min RHS for ratio-based stats/plots")
    parser.add_argument("--max-plot-points", type=int, default=200000,
                        help="Max points to keep for plotting")
    parser.add_argument("--plots", type=str, default="all",
                        choices=["none", "cdf", "hist", "scatter", "all"],
                        help="Which plots to generate")
    return parser.parse_args()


def _downsample(values: List[float], max_points: int) -> List[float]:
    if max_points <= 0 or len(values) <= max_points:
        return values
    idx = np.random.choice(len(values), size=max_points, replace=False)
    return [values[i] for i in idx]


def _append_capped(store: Dict[int, List[float]], key: int, values: np.ndarray, max_points: int):
    if max_points <= 0:
        return
    bucket = store.setdefault(key, [])
    bucket.extend(values.tolist())
    if len(bucket) > max_points:
        idx = np.random.choice(len(bucket), size=max_points, replace=False)
        store[key] = [bucket[i] for i in idx]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dfs = [pd.read_parquet(p) for p in args.input]
    df = pd.concat(dfs, ignore_index=True)

    total = 0
    violations = 0
    ratio_sum = 0.0
    slack_sum = 0.0

    ratio_sample: List[float] = []
    slack_sample: List[float] = []
    lhs_sample: List[float] = []
    rhs_sample: List[float] = []

    per_s: Dict[int, Dict[str, float]] = {}
    per_s_lhs: Dict[int, List[float]] = {}
    per_s_rhs: Dict[int, List[float]] = {}
    per_s_slack: Dict[int, List[float]] = {}

    for row in df.itertuples(index=False):
        lhs = np.asarray(row.lhs_tv, dtype=np.float32)
        rhs = np.asarray(row.rhs_tv, dtype=np.float32)
        if lhs.size == 0:
            continue

        total += lhs.size
        violations += int(np.sum(lhs > rhs + args.violation_eps))

        ratios = lhs / (rhs + args.eps)
        slacks = rhs - lhs

        ratio_sum += float(ratios.sum())
        slack_sum += float(slacks.sum())

        ratio_sample.extend(ratios.tolist())
        slack_sample.extend(slacks.tolist())
        lhs_sample.extend(lhs.tolist())
        rhs_sample.extend(rhs.tolist())

        s_size = int(row.s_size)
        bucket = per_s.setdefault(
            s_size,
            {"count": 0, "viol": 0, "le": 0, "eq": 0, "ratio_sum": 0.0, "slack_sum": 0.0},
        )
        bucket["count"] += lhs.size
        bucket["viol"] += int(np.sum(lhs > rhs + args.violation_eps))
        bucket["le"] += int(np.sum(rhs <= lhs + args.violation_eps))
        bucket["eq"] += int(np.sum(np.abs(lhs - rhs) <= args.violation_eps))
        bucket["ratio_sum"] += float(ratios.sum())
        bucket["slack_sum"] += float(slacks.sum())

        _append_capped(per_s_lhs, s_size, lhs, args.max_plot_points)
        _append_capped(per_s_rhs, s_size, rhs, args.max_plot_points)
        _append_capped(per_s_slack, s_size, slacks, args.max_plot_points)

    if total == 0:
        raise RuntimeError("No valid samples found in input files.")

    # Downsample for plotting/quantiles
    ratio_sample = _downsample(ratio_sample, args.max_plot_points)
    slack_sample = _downsample(slack_sample, args.max_plot_points)
    lhs_sample = _downsample(lhs_sample, args.max_plot_points)
    rhs_sample = _downsample(rhs_sample, args.max_plot_points)

    ratio_arr = np.asarray(ratio_sample, dtype=np.float32)
    slack_arr = np.asarray(slack_sample, dtype=np.float32)
    lhs_arr = np.asarray(lhs_sample, dtype=np.float32)
    rhs_arr = np.asarray(rhs_sample, dtype=np.float32)

    ratio_mask = rhs_arr >= args.rhs_min
    ratio_arr_f = ratio_arr[ratio_mask]
    rhs_arr_f = rhs_arr[ratio_mask]
    lhs_arr_f = lhs_arr[ratio_mask]
    slack_arr_f = (rhs_arr_f - lhs_arr_f) if rhs_arr_f.size > 0 else np.asarray([], dtype=np.float32)
    viol_f = int(np.sum(lhs_arr_f > rhs_arr_f + args.violation_eps)) if rhs_arr_f.size > 0 else 0
    viol_rate_f = float(viol_f / rhs_arr_f.size) if rhs_arr_f.size > 0 else None

    summary = {
        "total_pairs": int(total),
        "violation_rate": float(violations / total),
        "rhs_below_min_fraction": float(1.0 - float(ratio_mask.mean())) if ratio_mask.size > 0 else 0.0,
        "violation_rate_rhs_min": viol_rate_f,
        "mean_ratio": float(ratio_sum / total),
        "mean_slack_rhs_minus_lhs": float(slack_sum / total),
        "ratio_quantiles": {
            "p5": float(np.percentile(ratio_arr, 5)),
            "p50": float(np.percentile(ratio_arr, 50)),
            "p95": float(np.percentile(ratio_arr, 95)),
        },
        "slack_quantiles": {
            "p5": float(np.percentile(slack_arr, 5)),
            "p50": float(np.percentile(slack_arr, 50)),
            "p95": float(np.percentile(slack_arr, 95)),
        },
        "ratio_filtered": {
            "rhs_min": float(args.rhs_min),
            "count": int(ratio_arr_f.size),
            "mean_ratio": float(ratio_arr_f.mean()) if ratio_arr_f.size > 0 else None,
            "p5": float(np.percentile(ratio_arr_f, 5)) if ratio_arr_f.size > 0 else None,
            "p50": float(np.percentile(ratio_arr_f, 50)) if ratio_arr_f.size > 0 else None,
            "p95": float(np.percentile(ratio_arr_f, 95)) if ratio_arr_f.size > 0 else None,
        },
        "per_s_size": {},
    }

    for s_size, bucket in sorted(per_s.items()):
        count = bucket["count"]
        summary["per_s_size"][str(s_size)] = {
            "count": int(count),
            "violation_rate": float(bucket["viol"] / count),
            "mean_ratio": float(bucket["ratio_sum"] / count),
            "mean_slack_rhs_minus_lhs": float(bucket["slack_sum"] / count),
        }

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote summary to {summary_path}")

    if args.plots == "none":
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Setup academic style
    _setup_academic_style()
    colors = _get_colors()

    if args.plots in ("cdf", "all"):
        if ratio_arr_f.size > 0:
            xs = np.sort(ratio_arr_f)
            ys = np.linspace(0, 1, len(xs), endpoint=True)
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            ax.plot(xs, ys, color=colors[0], linewidth=LINE_WIDTH)
            ax.axvline(1.0, color=colors[3], linestyle="--", linewidth=LINE_WIDTH_REFERENCE, 
                      label="Ratio = 1")
            
            lo, hi = np.percentile(xs, [1, 99])
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                ax.set_xlim(lo, hi)
            
            ax.set_xlabel("LHS / RHS")
            ax.set_ylabel("Cumulative Probability")
            ax.set_title(f"Synergy Ratio CDF (RHS ≥ {args.rhs_min:g})")
            ax.grid(True, alpha=0.3, axis='y', linestyle='-', linewidth=0.5)
            ax.legend(loc="lower right", frameon=True)
            
            cdf_path = os.path.join(args.output_dir, "ratio_cdf")
            _save_figure(fig, cdf_path)

    if args.plots in ("hist", "all"):
        if ratio_arr_f.size > 0:
            lo, hi = np.percentile(ratio_arr_f, [1, 99])
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            ax.hist(ratio_arr_f, bins=60, range=(lo, hi), color=colors[0], 
                   edgecolor='white', linewidth=0.5, alpha=0.85)
            ax.axvline(1.0, color=colors[3], linestyle="--", linewidth=LINE_WIDTH_REFERENCE)
            
            ax.set_xlabel("LHS / RHS")
            ax.set_ylabel("Count")
            ax.set_title(f"Synergy Ratio Distribution (RHS ≥ {args.rhs_min:g})")
            ax.grid(True, alpha=0.3, axis='y', linestyle='-', linewidth=0.5)
            
            hist_path = os.path.join(args.output_dir, "ratio_hist")
            _save_figure(fig, hist_path)

    if args.plots in ("scatter", "all"):
        if rhs_arr.size > 0:
            rhs_max = float(np.percentile(rhs_arr, 99.5))
            lhs_max = float(np.percentile(lhs_arr, 99.5))
            rhs_max = max(rhs_max, 1e-3)
            lhs_max = max(lhs_max, 1e-3)
            rhs_max = min(rhs_max, 6.0)
            lhs_max = min(lhs_max, 1.0)

            fig, ax = plt.subplots(figsize=FIG_SIZE)
            hb = ax.hexbin(rhs_arr, lhs_arr, gridsize=60, bins="log", mincnt=1, 
                          cmap='viridis')
            ax.plot([0, rhs_max], [0, rhs_max], color=colors[3], linestyle="--", 
                   linewidth=LINE_WIDTH_REFERENCE, label="LHS = RHS")
            ax.set_xlim(0, rhs_max)
            ax.set_ylim(0, lhs_max)
            ax.set_xlabel("RHS (Sum of Pairwise TV)")
            ax.set_ylabel("LHS (Joint TV)")
            ax.set_title("Synergy Validation: LHS vs RHS")
            
            cbar = fig.colorbar(hb, ax=ax)
            cbar.set_label("Count (log₁₀)", fontsize=FONT_SIZE_LABEL)
            cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)
            
            ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
            ax.legend(loc="upper left", frameon=True)
            
            # Re-enable right spine for colorbar
            ax.spines['right'].set_visible(True)
            
            scatter_path = os.path.join(args.output_dir, "lhs_vs_rhs")
            _save_figure(fig, scatter_path)

    if args.plots in ("all", "hist", "cdf"):
        # Slack histogram (RHS - LHS)
        if slack_arr.size > 0:
            lo, hi = np.percentile(slack_arr, [1, 99])
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            ax.hist(slack_arr, bins=60, range=(lo, hi), color=colors[2], 
                   edgecolor='white', linewidth=0.5, alpha=0.85)
            ax.axvline(0.0, color=colors[3], linestyle="--", linewidth=LINE_WIDTH_REFERENCE)
            
            ax.set_xlabel("RHS − LHS")
            ax.set_ylabel("Count")
            ax.set_title("Slack Distribution (RHS − LHS)")
            ax.grid(True, alpha=0.3, axis='y', linestyle='-', linewidth=0.5)
            
            slack_hist_path = os.path.join(args.output_dir, "slack_hist")
            _save_figure(fig, slack_hist_path)

            # Slack CDF
            xs = np.sort(slack_arr)
            ys = np.linspace(0, 1, len(xs), endpoint=True)
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            ax.plot(xs, ys, color=colors[2], linewidth=LINE_WIDTH)
            ax.axvline(0.0, color=colors[3], linestyle="--", linewidth=LINE_WIDTH_REFERENCE,
                      label="Slack = 0")
            
            ax.set_xlabel("RHS − LHS")
            ax.set_ylabel("Cumulative Probability")
            ax.set_title("Slack CDF (RHS − LHS)")
            ax.grid(True, alpha=0.3, axis='y', linestyle='-', linewidth=0.5)
            ax.legend(loc="lower right", frameon=True)
            
            slack_cdf_path = os.path.join(args.output_dir, "slack_cdf")
            _save_figure(fig, slack_cdf_path)

        # Hold rate by |S| (RHS >= LHS)
        if per_s:
            sizes = sorted(per_s.keys())
            hold_rates = [1.0 - (per_s[s]["viol"] / per_s[s]["count"]) for s in sizes]
            eq_rates = [per_s[s]["eq"] / per_s[s]["count"] for s in sizes]
            gt_rates = [max(0.0, hold_rates[i] - eq_rates[i]) for i in range(len(sizes))]
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            x_pos = np.arange(len(sizes))
            width = 0.6
            
            ax.bar(x_pos, gt_rates, width, color=colors[0], label="RHS > LHS", 
                  edgecolor='white', linewidth=0.5)
            ax.bar(x_pos, eq_rates, width, bottom=gt_rates, color=colors[2], 
                  label="RHS = LHS", edgecolor='white', linewidth=0.5)
            
            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(s) for s in sizes])
            ax.set_xlabel("|S|")
            ax.set_ylabel("P(RHS ≥ LHS)")
            ax.set_title("Assumption Hold Rate by Subset Size")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, axis="y", alpha=0.3, linestyle='-', linewidth=0.5)
            ax.legend(loc="lower right", frameon=True)
            
            hold_path = os.path.join(args.output_dir, "hold_rate_by_s")
            _save_figure(fig, hold_path)

            # RHS <= LHS rate by |S|
            le_rates = [per_s[s]["le"] / per_s[s]["count"] for s in sizes]
            lt_rates = [max(0.0, le_rates[i] - eq_rates[i]) for i in range(len(sizes))]
            
            fig, ax = plt.subplots(figsize=FIG_SIZE)
            ax.bar(x_pos, lt_rates, width, color=colors[3], label="RHS < LHS",
                  edgecolor='white', linewidth=0.5)
            ax.bar(x_pos, eq_rates, width, bottom=lt_rates, color=colors[2], 
                  label="RHS = LHS", edgecolor='white', linewidth=0.5)
            
            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(s) for s in sizes])
            ax.set_xlabel("|S|")
            ax.set_ylabel("P(RHS ≤ LHS)")
            ax.set_title("RHS ≤ LHS Rate by Subset Size")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, axis="y", alpha=0.3, linestyle='-', linewidth=0.5)
            ax.legend(loc="lower right", frameon=True)
            
            le_path = os.path.join(args.output_dir, "rhs_le_lhs_by_s")
            _save_figure(fig, le_path)

        # Violin plots for LHS/RHS by |S|
        if per_s_lhs and per_s_rhs:
            sizes = sorted(set(per_s_lhs.keys()) & set(per_s_rhs.keys()))
            lhs_data = [np.asarray(per_s_lhs[s], dtype=np.float32) for s in sizes]
            rhs_data = [np.asarray(per_s_rhs[s], dtype=np.float32) for s in sizes]

            all_vals = np.concatenate(lhs_data + rhs_data) if (lhs_data or rhs_data) else np.asarray([])
            if all_vals.size > 0:
                ymax = float(np.percentile(all_vals, 99))
                ymax = max(ymax, 1e-3)
                ymin = float(np.percentile(all_vals, 1))
                ymin = max(ymin, args.eps)
            else:
                ymax = 1.0
                ymin = args.eps

            positions_lhs = [s - 0.18 for s in sizes]
            positions_rhs = [s + 0.18 for s in sizes]

            fig, ax = plt.subplots(figsize=FIG_SIZE_WIDE)
            # Clamp to epsilon so log scale is well-defined
            lhs_plot = [np.maximum(d, args.eps) for d in lhs_data]
            rhs_plot = [np.maximum(d, args.eps) for d in rhs_data]

            v1 = ax.violinplot(lhs_plot, positions=positions_lhs, widths=0.28, 
                              showmeans=False, showextrema=False)
            v2 = ax.violinplot(rhs_plot, positions=positions_rhs, widths=0.28, 
                              showmeans=False, showextrema=False)

            for b in v1["bodies"]:
                b.set_facecolor(colors[0])
                b.set_alpha(0.75)
                b.set_edgecolor('white')
                b.set_linewidth(0.5)
            for b in v2["bodies"]:
                b.set_facecolor(colors[1])
                b.set_alpha(0.75)
                b.set_edgecolor('white')
                b.set_linewidth(0.5)

            ax.set_xticks(sizes)
            ax.set_xticklabels([str(s) for s in sizes])
            ax.set_xlabel("|S|")
            ax.set_ylabel("Total Variation")
            ax.set_title("LHS vs RHS Distribution by Subset Size")
            ax.set_yscale("log")
            ax.set_ylim(ymin, ymax)
            ax.grid(True, axis="y", alpha=0.3, linestyle='-', linewidth=0.5)
            ax.legend(
                handles=[
                    plt.Line2D([0], [0], color=colors[0], lw=6, label="LHS (Joint TV)"),
                    plt.Line2D([0], [0], color=colors[1], lw=6, label="RHS (Sum Pairwise)"),
                ],
                loc="upper right",
                frameon=True,
            )
            
            violin_path = os.path.join(args.output_dir, "violin_lhs_rhs_by_s")
            _save_figure(fig, violin_path)

        # Slack CDF per |S| (single figure with distinct line styles)
        if per_s_slack:
            sizes = sorted(per_s_slack.keys())

            sns.set_theme(style="ticks")
            fig, ax = plt.subplots(figsize=(3.5, 2.5))
            for i, s in enumerate(sizes):
                vals = np.asarray(per_s_slack[s], dtype=np.float32)
                if vals.size == 0:
                    continue
                xs = np.sort(vals)
                ys = np.linspace(0, 1, len(xs), endpoint=True)
                color_idx = i % len(colors)
                style_idx = i % len(LINE_STYLES)
                ax.plot(xs, ys, color=colors[color_idx], linestyle=LINE_STYLES[style_idx],
                       linewidth=1.0, label=f"$|S|={s}$")

            ax.axvline(0.0, color='black', linestyle="--", linewidth=0.7,
                      alpha=0.5, label="Slack $= 0$")
            ax.set_xlabel("Slack (RHS $-$ LHS)", fontsize=8)
            ax.set_ylabel("Cumulative Probability", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.25, linestyle='-', linewidth=0.4)
            ax.legend(fontsize=6, ncol=min(3, len(sizes)),
                     loc="lower right", frameon=True,
                     handlelength=1.5, columnspacing=0.8, labelspacing=0.3)
            sns.despine(ax=ax)
            fig.tight_layout()

            slack_by_s_path = os.path.join(args.output_dir, "slack_cdf_by_s")
            _save_figure(fig, slack_by_s_path)


if __name__ == "__main__":
    main()
