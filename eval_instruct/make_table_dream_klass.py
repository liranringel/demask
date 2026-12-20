#!/usr/bin/env python3
import argparse
import json
import os
import re
from datetime import datetime
from glob import glob
from typing import Dict, List, Optional, Tuple


DEFAULT_TASK_ORDER = [
    "mmlu_pro",
    "gsm8k_cot",
    "humaneval_instruct",
    "mbpp_instruct",
]

AVG_EXCLUDE_TASKS = {"gsm8k_cot"}


def parse_timestamp_from_path(path: str) -> Optional[datetime]:
    filename = os.path.basename(path)
    match = re.search(r"results_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.\d+)\.json", filename)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%dT%H-%M-%S.%f")
    except ValueError:
        return None


def select_latest(paths: List[str]) -> str:
    dated = []
    for path in paths:
        ts = parse_timestamp_from_path(path)
        dated.append((ts, path))
    dated.sort(key=lambda item: (item[0] is None, item[0]))
    return dated[-1][1]


def find_latest_result(base_dir: str, task: str, run_id: Optional[str]) -> Optional[str]:
    if run_id:
        pattern = os.path.join(base_dir, task, run_id, "**", "results_*.json")
        candidates = glob(pattern, recursive=True)
        if candidates:
            return select_latest(candidates)
        return None

    patterns = [
        os.path.join(base_dir, task, "results_*.json"),
        os.path.join(base_dir, task, "*", "**", "results_*.json"),
    ]
    candidates: List[str] = []
    for pattern in patterns:
        candidates.extend(glob(pattern, recursive=True))
    if not candidates:
        return None
    return select_latest(candidates)


def pick_metric(task_results: Dict[str, object]) -> Optional[Tuple[str, float, Optional[float]]]:
    if not task_results:
        return None

    candidates = []
    for key, value in task_results.items():
        if key == "alias":
            continue
        if "stderr" in key:
            continue
        if isinstance(value, (int, float)):
            candidates.append(key)

    if not candidates:
        return None

    def rank_key(k: str) -> int:
        if 'math_verify,none' in k:
            return 0
        if "pass@1" in k:
            return 1
        if "exact_match,flexible-extract" in k:
            return 2
        if "exact_match" in k:
            return 3
        if "acc" in k or "accuracy" in k:
            return 4
        return 5

    candidates.sort(key=rank_key)
    metric_key = candidates[0]
    metric_val = float(task_results[metric_key])

    stderr_key = None
    if "," in metric_key:
        metric_name, rest = metric_key.split(",", 1)
        stderr_key = f"{metric_name}_stderr,{rest}"
    else:
        stderr_key = f"{metric_key}_stderr"

    stderr_val = None
    if stderr_key in task_results and isinstance(task_results[stderr_key], (int, float)):
        stderr_val = float(task_results[stderr_key])

    return metric_key, metric_val, stderr_val


def load_scores(base_dir: str, tasks: List[str], run_id: Optional[str]) -> Dict[str, Dict[str, object]]:
    scores: Dict[str, Dict[str, object]] = {}
    for task in tasks:
        result_path = find_latest_result(base_dir, task, run_id)
        if not result_path:
            continue
        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        task_results = data.get("results", {}).get(task)
        if not task_results:
            continue

        metric = pick_metric(task_results)
        if not metric:
            continue
        metric_key, metric_val, stderr_val = metric
        total_time = data.get("total_evaluation_time_seconds") or data.get("eval_time_seconds")
        scores[task] = {
            "metric_key": metric_key,
            "metric_val": metric_val,
            "metric_stderr": stderr_val,
            "total_time_seconds": total_time,
            "result_path": result_path,
        }
    return scores


def format_task_label(task: str) -> str:
    """Format task names for publication-ready table."""
    mapping = {
        "mmlu_pro": "MMLU-Pro",
        "gsm8k_cot": "GSM8K",
        "humaneval_instruct": "HumanEval",
        "mbpp_instruct": "MBPP",
    }
    return mapping.get(task, task.replace("_", " ").title())


def fmt_score(val: Optional[float]) -> str:
    if val is None:
        return "--"
    return f"{val * 100:.1f}"


def fmt_time(val: Optional[float]) -> str:
    if val is None:
        return "--"
    try:
        return f"{float(val) / 60.0:.1f}"
    except (TypeError, ValueError):
        return "--"


def fmt_stderr(val: Optional[float]) -> Optional[str]:
    if val is None:
        return None
    return f"{val * 100:.1f}"


def format_metric(val: Optional[float], stderr: Optional[float], bold: bool) -> str:
    if val is None:
        return "--"
    text = fmt_score(val)
    best_text = f"\\textbf{{{text}}}" if bold else text

    stderr_text = fmt_stderr(stderr)
    if stderr_text is None:
        return best_text
    return f"{best_text} $\\pm$ {stderr_text}"


def bold_if_min(val: Optional[float], best: Optional[float]) -> str:
    if val is None:
        return "--"
    text = fmt_time(val)
    if best is None:
        return text
    try:
        if abs(float(val) - best) < 1e-9:
            return f"\\textbf{{{text}}}"
    except (TypeError, ValueError):
        return text
    return text


def compute_speedup(baseline_time: Optional[float], method_time: Optional[float]) -> Optional[float]:
    """Compute speedup factor relative to baseline."""
    if baseline_time is None or method_time is None:
        return None
    try:
        bt = float(baseline_time)
        mt = float(method_time)
        if mt <= 0:
            return None
        return bt / mt
    except (TypeError, ValueError):
        return None


def fmt_speedup(val: Optional[float]) -> str:
    if val is None:
        return "--"
    return f"{val:.1f}$\\times$"


def build_table(
    tasks: List[str],
    baselines: Dict[str, Dict[int, Dict[str, Dict[str, object]]]],
    baseline_algs: List[str],
    tokens_per_step_values: List[int],
    dream_dp: Dict[str, Dict[str, object]],
    klass: Dict[str, Dict[str, object]],
    label_dp: str,
    label_klass: str,
) -> str:
    # Transposed table: methods as rows, benchmarks as columns
    # Each cell shows: accuracy (speedup)
    methods = []
    alg_labels = {"entropy": "Entropy", "token_order": "Token Order", "top1": "Top-1"}
    for alg in baseline_algs:
        alg_lbl = alg_labels.get(alg, alg)
        for tps in tokens_per_step_values:
            methods.append((f"{alg_lbl} ({tps} tok)", baselines[alg][tps]))
    methods.append((label_klass, klass))
    methods.append((label_dp, dream_dp))

    # Filter tasks with data
    valid_tasks = []
    for task in tasks:
        has_data = any(m[1].get(task, {}).get("metric_val") is not None for m in methods)
        if has_data:
            valid_tasks.append(task)

    # Reference time for speedup: Entropy (1 tok) - the baseline from original Dream paper
    ref_method = methods[0][1]

    n_tasks = len(valid_tasks)
    lines = []
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Comparison of DEMASK and KLASS on Dream-7B. "
                 "Each cell shows accuracy (\\%) with speedup in parentheses, relative to Entropy (1 tok). "
                 "\\textbf{Bold}: best average accuracy (Avg excludes GSM8K).}")
    lines.append("\\label{tab:dream-klass}")
    lines.append("\\small")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    # Columns: Method | task1 | task2 | ... | Avg
    col_spec = "@{}l" + "c" * n_tasks + "c@{}"
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header
    task_headers = [format_task_label(t) for t in valid_tasks]
    header_parts = ["Method"] + task_headers + ["Avg"]
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    # Compute average accuracy for each method to find best (exclude GSM8K)
    avg_tasks = [t for t in valid_tasks if t not in AVG_EXCLUDE_TASKS]
    method_avgs = []
    for method_label, method_data in methods:
        acc_values = []
        for task in avg_tasks:
            val = method_data.get(task, {}).get("metric_val")
            if val is not None:
                acc_values.append(val)
        avg = sum(acc_values) / len(acc_values) if acc_values else None
        method_avgs.append(avg)

    best_avg = max([a for a in method_avgs if a is not None]) if any(a is not None for a in method_avgs) else None

    # Build rows with accuracy (speedup) format
    for method_idx, (method_label, method_data) in enumerate(methods):
        row_parts = [method_label]
        acc_values = []
        speedup_values = []

        for task in valid_tasks:
            data = method_data.get(task, {})
            val = data.get("metric_val")
            stderr = data.get("metric_stderr")

            # Compute speedup
            ref_time = ref_method.get(task, {}).get("total_time_seconds")
            method_time = data.get("total_time_seconds")
            spd = compute_speedup(ref_time, method_time)

            if val is not None:
                if task in avg_tasks:
                    acc_values.append(val)
                acc_text = f"{val * 100:.1f}"
                if stderr is not None:
                    acc_text = f"{acc_text}$\\pm${stderr * 100:.1f}"

                if spd is not None:
                    if task in avg_tasks:
                        speedup_values.append(spd)
                    cell = f"{acc_text} ({spd:.1f}$\\times$)"
                else:
                    cell = acc_text
                row_parts.append(cell)
            else:
                row_parts.append("--")

        # Average accuracy and speedup
        avg_acc = sum(acc_values) / len(acc_values) if acc_values else None
        avg_spd = sum(speedup_values) / len(speedup_values) if speedup_values else None
        is_best_avg = avg_acc is not None and best_avg is not None and abs(avg_acc - best_avg) < 1e-9
        if avg_acc is not None and avg_spd is not None:
            avg_text = f"{avg_acc * 100:.1f}"
            if is_best_avg:
                avg_text = f"\\textbf{{{avg_text}}}"
            row_parts.append(f"{avg_text} ({avg_spd:.1f}$\\times$)")
        elif avg_acc is not None:
            avg_text = f"{avg_acc * 100:.1f}"
            if is_best_avg:
                avg_text = f"\\textbf{{{avg_text}}}"
            row_parts.append(avg_text)
        else:
            row_parts.append("--")

        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LaTeX table comparing Dream/KLASS runs.")
    parser.add_argument("--baseline-dir", default="output_orig_dream")
    parser.add_argument("--baseline-algs", default="entropy,top1,token_order", help="Comma-separated baseline algorithms")
    parser.add_argument("--tokens-per-step", default="1,2", help="Comma-separated tokens_per_step values for baseline")
    parser.add_argument("--dream-dir", default="output_dream")
    parser.add_argument("--klass-dir", default="output_dream_klass")
    parser.add_argument("--dream-dp-run", default="stop0.04_top10.9")
    parser.add_argument("--klass-run", default="stop0.0003_top10.9")
    parser.add_argument("--out", default="dream_klass_table.tex")
    parser.add_argument(
        "--tasks",
        default="",
        help="Comma-separated list of tasks to include. Defaults to eval script order.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    baseline_dir = (
        args.baseline_dir
        if os.path.isabs(args.baseline_dir)
        else os.path.join(script_dir, args.baseline_dir)
    )
    dream_dir = args.dream_dir if os.path.isabs(args.dream_dir) else os.path.join(script_dir, args.dream_dir)
    klass_dir = args.klass_dir if os.path.isabs(args.klass_dir) else os.path.join(script_dir, args.klass_dir)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(script_dir, args.out)

    if args.tasks.strip():
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        tasks = DEFAULT_TASK_ORDER

    tokens_per_step_values = [int(x.strip()) for x in args.tokens_per_step.split(",")]
    baseline_algs = [a.strip() for a in args.baseline_algs.split(",")]

    # Load baseline scores for each (alg, tokens_per_step) combination
    # Directory structure: output_orig_dream/<tokens_per_step>/<alg>/<task>
    baselines = {}
    for alg in baseline_algs:
        baselines[alg] = {}
        for tps in tokens_per_step_values:
            tps_dir = os.path.join(baseline_dir, str(tps), alg)
            baselines[alg][tps] = load_scores(tps_dir, tasks, None)

    dream_dp = load_scores(dream_dir, tasks, args.dream_dp_run)
    klass = load_scores(klass_dir, tasks, args.klass_run)

    table = build_table(
        tasks,
        baselines,
        baseline_algs,
        tokens_per_step_values,
        dream_dp,
        klass,
        label_dp="DEMASK (ours)",
        label_klass="KLASS",
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"Wrote {out_path}")
    print(table)


if __name__ == "__main__":
    main()
