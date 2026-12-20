#!/usr/bin/env python3
"""Plot accuracy vs used_steps_mean from grid search results for multiple models."""

import json
import glob
import os
import re
from datetime import datetime

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


def load_results_learned_tv(base_dir="output_grid_search/gsm8k"):
    """Load results from learned_tv model grid search."""
    results = []
    
    pattern = os.path.join(base_dir, "*/*/results_*.json")
    result_files = glob.glob(pattern)
    
    for filepath in result_files:
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            
            accuracy = data["results"]["gsm8k_cot"]["exact_match,flexible-extract"]
            used_steps_mean = data["diffusion_statistics"]["used_steps_mean"]
            stop_threshold = data["config"]["gen_kwargs"]["stop_threshold"]
            top1_threshold = data["config"]["gen_kwargs"]["top1_threshold"]
            eval_time = float(data.get("total_evaluation_time_seconds", 0))
            
            results.append({
                "accuracy": accuracy,
                "used_steps_mean": used_steps_mean,
                "eval_time_seconds": eval_time,
                "threshold1": stop_threshold,
                "threshold2": top1_threshold,
                "model": "DEMASK",
            })
            
        except (KeyError, json.JSONDecodeError) as e:
            continue
    
    return results


def load_results_klass(base_dir="output_grid_search_klass/gsm8k"):
    """Load results from KLASS model grid search."""
    results = []
    
    pattern = os.path.join(base_dir, "*/*/results_*.json")
    result_files = glob.glob(pattern)
    
    for filepath in result_files:
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            
            accuracy = data["results"]["gsm8k_cot"]["exact_match,flexible-extract"]
            used_steps_mean = data["diffusion_statistics"]["used_steps_mean"]
            kl_threshold = data["config"]["gen_kwargs"]["kl_threshold"]
            conf_threshold = data["config"]["gen_kwargs"]["conf_threshold"]
            eval_time = float(data.get("total_evaluation_time_seconds", 0))
            
            results.append({
                "accuracy": accuracy,
                "used_steps_mean": used_steps_mean,
                "eval_time_seconds": eval_time,
                "threshold1": kl_threshold,
                "threshold2": conf_threshold,
                "model": "KLASS",
            })
            
        except (KeyError, json.JSONDecodeError) as e:
            continue
    
    return results


def parse_timestamp_from_path(path: str):
    filename = os.path.basename(path)
    match = re.search(r"results_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.\d+)\.json", filename)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%dT%H-%M-%S.%f")
    except ValueError:
        return None


def select_latest(paths):
    dated = []
    for path in paths:
        dated.append((parse_timestamp_from_path(path), path))
    dated.sort(key=lambda item: (item[0] is None, item[0]))
    return dated[-1][1]


def _pick_gsm8k_accuracy(task_results):
    if not task_results:
        return None
    preferred_keys = [
        "exact_match,flexible-extract",
        "exact_match",
        "acc",
        "accuracy",
    ]
    for key in preferred_keys:
        value = task_results.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    for key, value in task_results.items():
        if isinstance(value, (int, float)):
            return float(value)
    return None


def load_baseline_orig_dream(base_dir="output_orig_dream"):
    """Load baseline results including accuracy, steps, and time.
    
    Uses entropy/gsm8k_cot results (entropy baseline).
    """
    # Use entropy baseline from run 1
    pattern = os.path.join(base_dir, "1/entropy/gsm8k_cot/**/results_*.json")
    result_files = glob.glob(pattern, recursive=True)
    if not result_files:
        return None
    latest = select_latest(result_files)
    try:
        with open(latest, "r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    task_results = (data.get("results") or {}).get("gsm8k_cot")
    accuracy = _pick_gsm8k_accuracy(task_results)
    if accuracy is None:
        return None

    # Extract steps and time
    used_steps_mean = None
    eval_time_seconds = None
    if "diffusion_statistics" in data:
        used_steps_mean = data["diffusion_statistics"].get("used_steps_mean")
    eval_time_seconds = data.get("total_evaluation_time_seconds")

    return {
        "accuracy": accuracy,
        "used_steps_mean": used_steps_mean,
        "eval_time_seconds": eval_time_seconds,
    }


def adjust_lightness(color, amount):
    """Adjust the lightness of a color. amount > 1 = lighter, < 1 = darker."""
    import colorsys
    c = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(*c)
    l = max(0, min(1, l * amount))
    return colorsys.hls_to_rgb(h, l, s)


def plot_results(results_tv, results_klass, output_path="grid_search_plot.png", baseline=None, baseline_label="Dream (1 TPF)"):
    """Plot both models on the same figure.
    
    Args:
        baseline: dict with keys 'accuracy', 'used_steps_mean', 'eval_time_seconds' or None
    """
    
    # === Academic Paper Style Configuration ===
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'legend.title_fontsize': 10,
        'axes.linewidth': 1.0,
        'lines.linewidth': 1.5,
        'lines.markersize': 6,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.major.size': 4,
        'ytick.major.size': 4,
    })
    
    sns.set_theme(style="ticks")
    
    # Double-column figure for academic papers
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # Filter out threshold=0 points (baseline) - they stretch the x-axis
    results_tv_filtered = [r for r in results_tv if r['threshold1'] != 0.0]
    results_klass_filtered = [r for r in results_klass if r['threshold1'] != 0.0]
    
    # Store color mappings for legends
    tv_legend_elements = []
    klass_legend_elements = []
    
    # Use colorblind-safe palette
    colors = sns.color_palette("colorblind")
    tv_color = colors[1]    # Orange - for DEMASK
    klass_color = colors[0]  # Blue - for KLASS
    
    # === Plot DEMASK (circles, solid lines) ===
    if results_tv_filtered:
        df_tv = pd.DataFrame(results_tv_filtered)
        df_tv = df_tv.sort_values(['threshold1', 'threshold2'])
        
        unique_t1 = sorted(df_tv['threshold1'].unique())
        unique_t2 = sorted(df_tv['threshold2'].unique())
        
        # Generate shades of the base color
        t2_min, t2_max = min(unique_t2), max(unique_t2)
        
        for t1_val in unique_t1:
            group = df_tv[df_tv['threshold1'] == t1_val].sort_values('threshold2')
            
            # Draw connecting line (solid for DEMASK)
            ax.plot(group['used_steps_mean'], group['accuracy'], 
                    color=adjust_lightness(tv_color, 0.9), 
                    linewidth=1.5, alpha=0.5, zorder=1, linestyle='-')
            
            # Plot each point
            for _, row in group.iterrows():
                if t2_max > t2_min:
                    darkness = 1.3 - 0.8 * (row['threshold2'] - t2_min) / (t2_max - t2_min)
                else:
                    darkness = 1.0
                point_color = adjust_lightness(tv_color, darkness)
                
                ax.scatter(row['used_steps_mean'], row['accuracy'],
                          c=[point_color], s=50, marker='o',
                          edgecolors='white', linewidths=0.5, zorder=2, alpha=0.9)
        
        # Single legend element for DEMASK
        tv_legend_elements.append(
            Line2D([0], [0], marker='o', color=tv_color,
                   markerfacecolor=tv_color, markersize=6,
                   markeredgecolor='white', markeredgewidth=0.5,
                   label='DEMASK (ours)', linestyle='-', linewidth=1.5)
        )
    
    # === Plot KLASS (squares, dashed lines) ===
    if results_klass_filtered:
        df_klass = pd.DataFrame(results_klass_filtered)
        df_klass = df_klass.sort_values(['threshold1', 'threshold2'])
        
        unique_t1 = sorted(df_klass['threshold1'].unique())
        unique_t2 = sorted(df_klass['threshold2'].unique())
        
        t2_min, t2_max = min(unique_t2), max(unique_t2)
        
        for t1_val in unique_t1:
            group = df_klass[df_klass['threshold1'] == t1_val].sort_values('threshold2')
            
            # Draw connecting line (dashed for KLASS - grayscale distinguishable)
            ax.plot(group['used_steps_mean'], group['accuracy'], 
                    color=adjust_lightness(klass_color, 0.9), 
                    linewidth=1.5, alpha=0.5, zorder=1, linestyle='--')
            
            # Plot each point (squares)
            for _, row in group.iterrows():
                if t2_max > t2_min:
                    darkness = 1.3 - 0.8 * (row['threshold2'] - t2_min) / (t2_max - t2_min)
                else:
                    darkness = 1.0
                point_color = adjust_lightness(klass_color, darkness)
                
                ax.scatter(row['used_steps_mean'], row['accuracy'],
                          c=[point_color], s=50, marker='s',
                          edgecolors='white', linewidths=0.5, zorder=2, alpha=0.9)
        
        # Single legend element for KLASS
        klass_legend_elements.append(
            Line2D([0], [0], marker='s', color=klass_color,
                   markerfacecolor=klass_color, markersize=6,
                   markeredgecolor='white', markeredgewidth=0.5,
                   label='KLASS', linestyle='--', linewidth=1.5)
        )
    
    # Plot baseline as a point + horizontal line (Orig Dream - 1 token/step)
    baseline_color = 'dimgray'
    if baseline is not None and baseline.get('accuracy') is not None:
        baseline_acc = baseline['accuracy']
        baseline_steps = baseline.get('used_steps_mean')
        
        # Always draw horizontal line for reference
        ax.axhline(y=baseline_acc, color=baseline_color, linestyle=':', linewidth=2, alpha=0.9, zorder=3)
        
        if baseline_steps is not None:
            y_offset = -40
            # Also plot as a point to show where baseline is on x-axis
            ax.scatter(baseline_steps, baseline_acc, 
                      c=[baseline_color], s=100, marker='*', 
                      edgecolors='white', linewidths=0.5, zorder=5, alpha=0.9)
            ax.annotate(f'{baseline_label}\nacc={baseline_acc:.3f}\nsteps={baseline_steps:.0f}',
                        xy=(baseline_steps, baseline_acc),
                        xytext=(-35, y_offset), textcoords='offset points',
                        fontsize=8, color=baseline_color,
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=baseline_color),
                        arrowprops=dict(arrowstyle='->', color=baseline_color, lw=1))
        else:
            ax.annotate(f'{baseline_label}: {baseline_acc:.3f}', 
                        xy=(0.02, baseline_acc), xycoords=('axes fraction', 'data'),
                        fontsize=8, color=baseline_color, va='bottom',
                        xytext=(0, 5), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Highlight specific points chosen as best trade-off
    # DEMASK: stop=0.08, conf=0.9
    highlight_tv = [r for r in results_tv_filtered if r['threshold1'] == 0.04 and r['threshold2'] == 0.9]
    if highlight_tv:
        ht = highlight_tv[0]
        ax.scatter(ht['used_steps_mean'], ht['accuracy'], 
                   s=150, facecolors='none', edgecolors=tv_color, linewidths=2, zorder=10, marker='o')
        ax.annotate(f"stop={ht['threshold1']}, conf={ht['threshold2']}\n"
                    f"acc={ht['accuracy']:.3f}, steps={ht['used_steps_mean']:.1f}",
                    xy=(ht['used_steps_mean'], ht['accuracy']),
                    xytext=(40, -100), textcoords='offset points',
                    fontsize=8, color=adjust_lightness(tv_color, 0.7),
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=tv_color),
                    arrowprops=dict(arrowstyle='->', color=tv_color, lw=1))
    
    # KLASS: kl_threshold=0.0003, conf=0.9
    highlight_klass = [r for r in results_klass_filtered if r['threshold1'] == 0.0003 and r['threshold2'] == 0.9]
    if highlight_klass:
        hk = highlight_klass[0]
        ax.scatter(hk['used_steps_mean'], hk['accuracy'], 
                   s=150, facecolors='none', edgecolors=klass_color, linewidths=2, zorder=10, marker='s')
        ax.annotate(f"kl={hk['threshold1']}, conf={hk['threshold2']}\n"
                    f"acc={hk['accuracy']:.3f}, steps={hk['used_steps_mean']:.1f}",
                    xy=(hk['used_steps_mean'], hk['accuracy']),
                    xytext=(-30, -75), textcoords='offset points',
                    fontsize=8, color=adjust_lightness(klass_color, 0.7),
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=klass_color),
                    arrowprops=dict(arrowstyle='->', color=klass_color, lw=1))
    
    # Compute and draw Pareto frontier
    all_results = results_tv_filtered + results_klass_filtered
    if all_results:
        accuracies = np.array([r['accuracy'] for r in all_results])
        used_steps = np.array([r['used_steps_mean'] for r in all_results])
        
        sorted_idx = np.argsort(used_steps)
        pareto_steps, pareto_acc = [], []
        max_acc = -1
        for idx in sorted_idx:
            if accuracies[idx] > max_acc:
                max_acc = accuracies[idx]
                pareto_steps.append(used_steps[idx])
                pareto_acc.append(accuracies[idx])
        
        ax.plot(pareto_steps, pareto_acc, 'k--', linewidth=1.5, alpha=0.7, zorder=0)
    
    # Create single legend
    legend_elements = tv_legend_elements + klass_legend_elements
    legend_elements.append(
        Line2D([0], [0], color='black', linestyle='--', 
               linewidth=1.5, alpha=0.7, label='Pareto frontier')
    )
    if baseline is not None and baseline.get('accuracy') is not None:
        legend_elements.append(
            Line2D([0], [0], color='dimgray', marker='*', markersize=8,
                   linestyle=':', linewidth=2, alpha=0.9, label=baseline_label)
        )
    ax.legend(handles=legend_elements, loc='lower right',
              frameon=True, framealpha=0.95, edgecolor='gray')
    
    # Labels (no bold, cleaner academic style)
    ax.set_xlabel("Mean Diffusion Steps")
    ax.set_ylabel("Accuracy")
    ax.set_title("GSM8K: Accuracy vs. Mean Diffusion Steps\n(darker points = higher confidence threshold)", 
                 fontsize=11)
    
    sns.despine(ax=ax)
    
    # Set axis limits
    ax.set_xlim(left=40)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Plot saved to {output_path}")
    
    pdf_path = output_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"PDF saved to {pdf_path}")
    
    plt.show()


def plot_results_time(results_tv, results_klass, output_path="grid_search_plot_time.png", baseline=None, baseline_label="Dream (1 TPF)"):
    """Plot both models on the same figure using evaluation time instead of steps.
    
    Args:
        baseline: dict with keys 'accuracy', 'used_steps_mean', 'eval_time_seconds' or None
    """
    
    # === Academic Paper Style Configuration ===
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'legend.title_fontsize': 10,
        'axes.linewidth': 1.0,
        'lines.linewidth': 1.5,
        'lines.markersize': 6,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.major.size': 4,
        'ytick.major.size': 4,
    })
    
    sns.set_theme(style="ticks")
    
    # Double-column figure for academic papers
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # Filter out results with no eval time AND threshold=0 (baseline stretches x-axis)
    results_tv_filtered = [r for r in results_tv if r['eval_time_seconds'] > 0 and r['threshold1'] != 0.0]
    results_klass_filtered = [r for r in results_klass if r['eval_time_seconds'] > 0 and r['threshold1'] != 0.0]
    
    # Convert time to minutes for readability
    for r in results_tv_filtered:
        r['eval_time_minutes'] = r['eval_time_seconds'] / 60
    for r in results_klass_filtered:
        r['eval_time_minutes'] = r['eval_time_seconds'] / 60
    
    # Store color mappings for legends
    tv_legend_elements = []
    klass_legend_elements = []
    
    # Use colorblind-safe palette
    colors = sns.color_palette("colorblind")
    tv_color = colors[1]    # Orange - for DEMASK
    klass_color = colors[0]  # Blue - for KLASS
    
    # === Plot DEMASK (circles, solid lines) ===
    if results_tv_filtered:
        df_tv = pd.DataFrame(results_tv_filtered)
        df_tv = df_tv.sort_values(['threshold1', 'threshold2'])
        
        unique_t1 = sorted(df_tv['threshold1'].unique())
        unique_t2 = sorted(df_tv['threshold2'].unique())
        
        t2_min, t2_max = min(unique_t2), max(unique_t2)
        
        for t1_val in unique_t1:
            group = df_tv[df_tv['threshold1'] == t1_val].sort_values('threshold2')
            
            ax.plot(group['eval_time_minutes'], group['accuracy'], 
                    color=adjust_lightness(tv_color, 0.9), 
                    linewidth=1.5, alpha=0.5, zorder=1, linestyle='-')
            
            for _, row in group.iterrows():
                if t2_max > t2_min:
                    darkness = 1.3 - 0.8 * (row['threshold2'] - t2_min) / (t2_max - t2_min)
                else:
                    darkness = 1.0
                point_color = adjust_lightness(tv_color, darkness)
                
                ax.scatter(row['eval_time_minutes'], row['accuracy'],
                          c=[point_color], s=50, marker='o',
                          edgecolors='white', linewidths=0.5, zorder=2, alpha=0.9)
        
        tv_legend_elements.append(
            Line2D([0], [0], marker='o', color=tv_color,
                   markerfacecolor=tv_color, markersize=6,
                   markeredgecolor='white', markeredgewidth=0.5,
                   label='DEMASK', linestyle='-', linewidth=1.5)
        )
    
    # === Plot KLASS (squares, dashed lines) ===
    if results_klass_filtered:
        df_klass = pd.DataFrame(results_klass_filtered)
        df_klass = df_klass.sort_values(['threshold1', 'threshold2'])
        
        unique_t1 = sorted(df_klass['threshold1'].unique())
        unique_t2 = sorted(df_klass['threshold2'].unique())
        
        t2_min, t2_max = min(unique_t2), max(unique_t2)
        
        for t1_val in unique_t1:
            group = df_klass[df_klass['threshold1'] == t1_val].sort_values('threshold2')
            
            ax.plot(group['eval_time_minutes'], group['accuracy'], 
                    color=adjust_lightness(klass_color, 0.9), 
                    linewidth=1.5, alpha=0.5, zorder=1, linestyle='--')
            
            for _, row in group.iterrows():
                if t2_max > t2_min:
                    darkness = 1.3 - 0.8 * (row['threshold2'] - t2_min) / (t2_max - t2_min)
                else:
                    darkness = 1.0
                point_color = adjust_lightness(klass_color, darkness)
                
                ax.scatter(row['eval_time_minutes'], row['accuracy'],
                          c=[point_color], s=50, marker='s',
                          edgecolors='white', linewidths=0.5, zorder=2, alpha=0.9)
        
        klass_legend_elements.append(
            Line2D([0], [0], marker='s', color=klass_color,
                   markerfacecolor=klass_color, markersize=6,
                   markeredgecolor='white', markeredgewidth=0.5,
                   label='KLASS', linestyle='--', linewidth=1.5)
        )
    
    # Plot baseline as a point + horizontal line (Orig Dream - 1 token/step)
    baseline_color = 'dimgray'
    if baseline is not None and baseline.get('accuracy') is not None:
        baseline_acc = baseline['accuracy']
        baseline_time = baseline.get('eval_time_seconds')
        
        # Always draw horizontal line for reference
        ax.axhline(y=baseline_acc, color=baseline_color, linestyle=':', linewidth=2, alpha=0.9, zorder=3)
        
        if baseline_time is not None:
            try:
                baseline_time_minutes = float(baseline_time) / 60
            except (TypeError, ValueError):
                baseline_time_minutes = None
            # Also plot as a point to show where baseline is on x-axis
            if baseline_time_minutes is not None:
                y_offset = -40
                ax.scatter(baseline_time_minutes, baseline_acc, 
                          c=[baseline_color], s=100, marker='*', 
                          edgecolors='white', linewidths=0.5, zorder=5, alpha=0.9)
                ax.annotate(f'{baseline_label}\nacc={baseline_acc:.3f}\ntime={baseline_time_minutes:.1f}min',
                            xy=(baseline_time_minutes, baseline_acc),
                            xytext=(10, y_offset), textcoords='offset points',
                            fontsize=8, color=baseline_color,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=baseline_color),
                            arrowprops=dict(arrowstyle='->', color=baseline_color, lw=1))
            else:
                ax.annotate(f'{baseline_label}: {baseline_acc:.3f}', 
                            xy=(0.02, baseline_acc), xycoords=('axes fraction', 'data'),
                            fontsize=8, color=baseline_color, va='bottom',
                            xytext=(0, 5), textcoords='offset points',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
        else:
            ax.annotate(f'{baseline_label}: {baseline_acc:.3f}', 
                        xy=(0.02, baseline_acc), xycoords=('axes fraction', 'data'),
                        fontsize=8, color=baseline_color, va='bottom',
                        xytext=(0, 5), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
    
    # Highlight specific points chosen as best trade-off
    # DEMASK: stop=0.08, conf=0.9
    highlight_tv = [r for r in results_tv_filtered if r['threshold1'] == 0.04 and r['threshold2'] == 0.9]
    if highlight_tv:
        ht = highlight_tv[0]
        ax.scatter(ht['eval_time_minutes'], ht['accuracy'], 
                   s=150, facecolors='none', edgecolors=tv_color, linewidths=2, zorder=10, marker='o')
        ax.annotate(f"stop={ht['threshold1']}, conf={ht['threshold2']}\n"
                    f"acc={ht['accuracy']:.3f}, time={ht['eval_time_minutes']:.1f}min",
                    xy=(ht['eval_time_minutes'], ht['accuracy']),
                    xytext=(40, -100), textcoords='offset points',
                    fontsize=8, color=adjust_lightness(tv_color, 0.7),
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=tv_color),
                    arrowprops=dict(arrowstyle='->', color=tv_color, lw=1))
    
    # KLASS: kl_threshold=0.0003, conf=0.9
    highlight_klass = [r for r in results_klass_filtered if r['threshold1'] == 0.0003 and r['threshold2'] == 0.9]
    if highlight_klass:
        hk = highlight_klass[0]
        ax.scatter(hk['eval_time_minutes'], hk['accuracy'], 
                   s=150, facecolors='none', edgecolors=klass_color, linewidths=2, zorder=10, marker='s')
        ax.annotate(f"kl={hk['threshold1']}, conf={hk['threshold2']}\n"
                    f"acc={hk['accuracy']:.3f}, time={hk['eval_time_minutes']:.1f}min",
                    xy=(hk['eval_time_minutes'], hk['accuracy']),
                    xytext=(-30, -75), textcoords='offset points',
                    fontsize=8, color=adjust_lightness(klass_color, 0.7),
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor=klass_color),
                    arrowprops=dict(arrowstyle='->', color=klass_color, lw=1))
    
    # Compute Pareto frontier
    all_results = results_tv_filtered + results_klass_filtered
    if all_results:
        accuracies = np.array([r['accuracy'] for r in all_results])
        eval_times = np.array([r['eval_time_minutes'] for r in all_results])
        
        sorted_idx = np.argsort(eval_times)
        pareto_times, pareto_acc = [], []
        max_acc = -1
        for idx in sorted_idx:
            if accuracies[idx] > max_acc:
                max_acc = accuracies[idx]
                pareto_times.append(eval_times[idx])
                pareto_acc.append(accuracies[idx])
        
        ax.plot(pareto_times, pareto_acc, 'k--', linewidth=1.5, alpha=0.7, zorder=0)
    
    # Create single legend
    legend_elements = tv_legend_elements + klass_legend_elements
    legend_elements.append(
        Line2D([0], [0], color='black', linestyle='--', 
               linewidth=1.5, alpha=0.7, label='Pareto frontier')
    )
    if baseline is not None and baseline.get('accuracy') is not None:
        legend_elements.append(
            Line2D([0], [0], color='dimgray', marker='*', markersize=8,
                   linestyle=':', linewidth=2, alpha=0.9, label=baseline_label)
        )
    ax.legend(handles=legend_elements, loc='lower right',
              frameon=True, framealpha=0.95, edgecolor='gray')
    
    # Labels
    ax.set_xlabel("Total Evaluation Time (minutes)")
    ax.set_ylabel("Accuracy")
    ax.set_title("GSM8K: Accuracy vs. Evaluation Time\n(darker points = higher confidence threshold)", 
                 fontsize=11)
    
    sns.despine(ax=ax)
    
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Time plot saved to {output_path}")
    
    pdf_path = output_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"PDF saved to {pdf_path}")
    
    plt.show()


def print_summary(results, model_name, t1_name, t2_name):
    """Print summary statistics for a model's results."""
    if not results:
        print(f"\n{model_name}: No results found")
        return
    
    df = pd.DataFrame(results)
    
    print(f"\n{'='*80}")
    print(f"{model_name} Results ({len(results)} files)")
    print(f"{'='*80}")
    print(f"{t1_name:<15} {t2_name:<15} {'accuracy':<12} {'used_steps_mean':<15}")
    print("-" * 80)
    
    df_sorted = df.sort_values('used_steps_mean')
    for _, r in df_sorted.iterrows():
        print(f"{r['threshold1']:<15} {r['threshold2']:<15} {r['accuracy']:<12.4f} {r['used_steps_mean']:<15.2f}")
    
    best = df.loc[df['accuracy'].idxmax()]
    print(f"\n✓ Best accuracy: {best['accuracy']:.4f} ({t1_name}={best['threshold1']}, {t2_name}={best['threshold2']}, steps={best['used_steps_mean']:.1f})")
    
    fast_good = df[df['accuracy'] >= 0.80]
    if len(fast_good) > 0:
        fastest = fast_good.loc[fast_good['used_steps_mean'].idxmin()]
        print(f"✓ Fastest ≥80% acc: {fastest['accuracy']:.4f} ({t1_name}={fastest['threshold1']}, {t2_name}={fastest['threshold2']}, steps={fastest['used_steps_mean']:.1f})")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    tv_dir = os.path.join(script_dir, "output_grid_search_dream/gsm8k")
    klass_dir = os.path.join(script_dir, "output_grid_search_klass/gsm8k")
    output_path = os.path.join(script_dir, "grid_search_plot.png")
    # Use entropy baseline - search recursively
    baseline_dir = os.path.join(script_dir, "output_orig_dream")
    
    print("Loading DEMASK results...")
    results_tv = load_results_learned_tv(tv_dir)
    print(f"Found {len(results_tv)} DEMASK result files")
    
    print("\nLoading KLASS results...")
    results_klass = load_results_klass(klass_dir)
    print(f"Found {len(results_klass)} KLASS result files")

    baseline = load_baseline_orig_dream(baseline_dir)
    if baseline is None:
        print("No Orig Dream baseline results found; skipping baseline point.")
    else:
        print(f"Orig Dream baseline: acc={baseline['accuracy']:.4f}, steps={baseline.get('used_steps_mean')}, time={baseline.get('eval_time_seconds')}s")
    
    # Print summaries
    print_summary(results_tv, "DEMASK", "stop_threshold", "top1_threshold")
    print_summary(results_klass, "KLASS", "kl_threshold", "conf_threshold")
    
    # Create plots
    plot_results(results_tv, results_klass, output_path, baseline=baseline)
    
    # Create time-based plot
    time_output_path = os.path.join(script_dir, "grid_search_plot_time.png")
    plot_results_time(results_tv, results_klass, time_output_path, baseline=baseline)


if __name__ == "__main__":
    main()
