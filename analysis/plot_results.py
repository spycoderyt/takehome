#!/usr/bin/env python3
"""
plot_results.py — Generate analysis plots for Long Diagnostic RCA benchmark results.

Figures:
1. Primary Score Heatmap (accuracy) - OLD STYLE
2. Wall Clock Time Heatmap (column-relative)
3. Input Tokens Heatmap (column-relative)
4. Output Tokens Heatmap (column-relative)
5. Total Cost Heatmap (column-relative)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASELINES_DIR = Path("baselines")
OUTPUT_DIR = Path("analysis/figures")

# Model ordering: flat models first, then RLM, then RLM with tools
MODEL_ORDER = [
    # Flat models
    ("gemini_2.0_flash", "Gemini 2.0 Flash", "flat"),
    ("gemini_2.5_flash", "Gemini 2.5 Flash", "flat"),
    ("qwen3_coder_flash", "Qwen3 Coder Flash", "flat"),
    ("grok_4_fast", "Grok 4.1 Fast", "flat"),
    # RLM models
    ("rlm_gemini_2.0_flash", "Gemini 2.0 Flash RLM", "rlm"),
    ("rlm_gemini_2.5_flash", "Gemini 2.5 Flash RLM", "rlm"),
    # RLM with tools
    ("rlm_extended_gemini_2.5_flash", "Gemini 2.5 Flash RLM+Tools", "rlm_extended"),
]

# Column definitions: (diagnostic, sub_key, label)
COLUMNS = [
    ("evidence_position", "early", "EP\nearly"),
    ("evidence_position", "middle", "EP\nmid"),
    ("evidence_position", "late", "EP\nlate"),
    ("whitespace_noise", 4, "WN\n4k"),
    ("whitespace_noise", 16, "WN\n16k"),
    ("whitespace_noise", 64, "WN\n32k"),
    ("whitespace_noise", 128, "WN\n64k"),
    ("semantic_distractor", "none", "SD\n0%"),
    ("semantic_distractor", "low", "SD\n10%"),
    ("semantic_distractor", "medium", "SD\n25%"),
    ("semantic_distractor", "high", "SD\n50%"),
]


def load_all_results() -> dict[str, list[dict]]:
    """Load all results from baselines/ directory."""
    runs = {}
    if BASELINES_DIR.exists():
        for run_dir in sorted(BASELINES_DIR.iterdir()):
            if run_dir.is_dir():
                results = [json.loads(f.read_text()) for f in sorted(run_dir.glob("result_*.json"))]
                if results:
                    runs[run_dir.name] = results
    return runs


def get_cell_values(results: list[dict], diag: str, sub_key, metric: str) -> list[float]:
    """Get all metric values for a specific diagnostic/sub combination."""
    values = []
    for r in results:
        if r.get("diagnostic") != diag:
            continue
        
        match = False
        if diag == "evidence_position":
            match = r.get("position_variant") == sub_key
        elif diag == "whitespace_noise":
            match = r.get("context_length_k") == sub_key
        elif diag == "semantic_distractor":
            match = r.get("position_variant") == sub_key
        
        if match:
            if metric == "primary_score":
                val = r.get("scores", {}).get("primary_score")
            elif metric == "wall_clock_s":
                val = r.get("usage", {}).get("wall_clock_s")
            elif metric == "input_tokens":
                usage = r.get("usage", {})
                val = usage.get("total_input_tokens") or usage.get("prompt_tokens")
            elif metric == "output_tokens":
                usage = r.get("usage", {})
                val = usage.get("total_output_tokens") or usage.get("completion_tokens")
            elif metric == "total_cost":
                usage = r.get("usage", {})
                val = usage.get("total_cost")
                if val is None and usage.get("prompt_tokens"):
                    inp = usage.get("prompt_tokens", 0)
                    out = usage.get("completion_tokens", 0)
                    val = (inp * 0.1 + out * 0.3) / 1_000_000
            else:
                val = None
            
            if val is not None:
                values.append(val)
    
    return values


def get_cell_value(results: list[dict], diag: str, sub_key, metric: str) -> float | None:
    """Get average metric value for a specific diagnostic/sub combination."""
    values = get_cell_values(results, diag, sub_key, metric)
    return np.mean(values) if values else None


def get_cell_std(results: list[dict], diag: str, sub_key, metric: str) -> float | None:
    """Get standard deviation of metric values for a specific diagnostic/sub combination."""
    values = get_cell_values(results, diag, sub_key, metric)
    return np.std(values) if len(values) > 1 else None


def plot_main_heatmap(runs: dict[str, list[dict]], output_path: Path):
    """Create the main results heatmap with all subdivisions - OLD STYLE."""
    # Get available models in order
    available_models = [(key, name, mode) for key, name, mode in MODEL_ORDER if key in runs]
    if not available_models:
        print("No models found")
        return
    
    model_names = [name for _, name, _ in available_models]
    model_keys = [key for key, _, _ in available_models]
    
    col_labels = ["EP\nearly", "EP\nmid", "EP\nlate", "WN\n4k", "WN\n16k", "WN\n32k", "WN\n64k", "SD\n0%", "SD\n10%", "SD\n25%", "SD\n50%"]
    
    data_matrix = []
    for model_key in model_keys:
        results = runs.get(model_key, [])
        row = []
        for diag, sub_key, _ in COLUMNS:
            val = get_cell_value(results, diag, sub_key, "primary_score")
            row.append(val if val is not None else 0)
        data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    n_rows = len(model_names)
    fig_height = max(3, 0.6 * n_rows + 1)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    im = ax.imshow(data_matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(model_names, fontsize=11)
    
    for i in range(len(model_names)):
        for j in range(len(col_labels)):
            val = data_matrix[i, j]
            color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
    
    ax.axvline(x=2.5, color="black", linewidth=2)
    ax.axvline(x=6.5, color="black", linewidth=2)
    
    # Horizontal lines between model types
    flat_count = sum(1 for k, _, m in available_models if m == "flat")
    rlm_count = sum(1 for k, _, m in available_models if m == "rlm")
    if flat_count > 0 and (rlm_count > 0 or any(m == "rlm_extended" for _, _, m in available_models)):
        ax.axhline(y=flat_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    if rlm_count > 0 and any(m == "rlm_extended" for _, _, m in available_models):
        ax.axhline(y=flat_count + rlm_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    
    ax.text(1, -0.7, "Evidence Position", ha="center", fontsize=10, fontweight="bold")
    ax.text(4.5, -0.7, "Whitespace Noise", ha="center", fontsize=10, fontweight="bold")
    ax.text(8.5, -0.7, "Semantic Distractor", ha="center", fontsize=10, fontweight="bold")
    
    ax.set_title("Long Diagnostic RCA: Primary Score by Model and Diagnostic", fontsize=12, fontweight="bold", pad=25)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Primary Score", fontsize=10)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_metric_heatmap(
    runs: dict[str, list[dict]],
    metric: str,
    title: str,
    subtitle: str,
    output_path: Path,
    fmt: str = ".1f",
    column_relative: bool = True,
):
    """Create a heatmap for a given metric."""
    available_models = [(key, name, mode) for key, name, mode in MODEL_ORDER if key in runs]
    if not available_models:
        print(f"Skipping {output_path.name}: no models")
        return
    
    model_names = [name for _, name, _ in available_models]
    model_keys = [key for key, _, _ in available_models]
    col_labels = [col[2] for col in COLUMNS]
    
    # Build matrix
    matrix = []
    for model_key in model_keys:
        results = runs.get(model_key, [])
        row = []
        for diag, sub_key, _ in COLUMNS:
            val = get_cell_value(results, diag, sub_key, metric)
            row.append(val if val is not None else np.nan)
        matrix.append(row)
    
    matrix = np.array(matrix)
    
    # Normalization
    if column_relative:
        col_maxes = np.nanmax(matrix, axis=0)
        col_maxes[col_maxes == 0] = 1
        norm_matrix = matrix / col_maxes
    else:
        # Global normalization
        global_max = np.nanmax(matrix)
        if global_max == 0:
            global_max = 1
        norm_matrix = matrix / global_max
    
    n_rows = len(model_names)
    fig_height = max(3, 0.6 * n_rows + 1)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    
    im = ax.imshow(norm_matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(model_names, fontsize=11)
    
    for i in range(n_rows):
        for j in range(len(col_labels)):
            val = matrix[i, j]
            norm_val = norm_matrix[i, j] if not np.isnan(norm_matrix[i, j]) else 0.5
            
            if np.isnan(val):
                text = "—"
                color = "gray"
            else:
                if fmt == ".1f":
                    text = f"{val:.1f}s"
                elif fmt == ".0f":
                    text = f"{val/1000:.0f}k" if val >= 1000 else f"{val:.0f}"
                elif fmt == "$":
                    text = f"${val:.3f}" if val < 1 else f"${val:.2f}"
                else:
                    text = f"{val:.2f}"
                color = "white" if norm_val > 0.5 else "black"
            
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    
    ax.axvline(x=2.5, color="black", linewidth=2)
    ax.axvline(x=6.5, color="black", linewidth=2)
    
    flat_count = sum(1 for k, _, m in available_models if m == "flat")
    rlm_count = sum(1 for k, _, m in available_models if m == "rlm")
    if flat_count > 0 and (rlm_count > 0 or any(m == "rlm_extended" for _, _, m in available_models)):
        ax.axhline(y=flat_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    if rlm_count > 0 and any(m == "rlm_extended" for _, _, m in available_models):
        ax.axhline(y=flat_count + rlm_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    
    ax.text(1, -0.7, "Evidence Position", ha="center", fontsize=10, fontweight="bold")
    ax.text(4.5, -0.7, "Whitespace Noise", ha="center", fontsize=10, fontweight="bold")
    ax.text(8.5, -0.7, "Semantic Distractor", ha="center", fontsize=10, fontweight="bold")
    
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=25)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Relative (per-column, lower=better)", fontsize=9)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_variance_heatmap(
    runs: dict[str, list[dict]],
    metric: str,
    title: str,
    subtitle: str,
    output_path: Path,
    fmt: str = ".1f",
    rlm_only: bool = False,
):
    """Create a heatmap showing standard deviation (variance) for a given metric."""
    if rlm_only:
        available_models = [(key, name, mode) for key, name, mode in MODEL_ORDER 
                           if key in runs and mode in ("rlm", "rlm_extended")]
    else:
        available_models = [(key, name, mode) for key, name, mode in MODEL_ORDER if key in runs]
    if not available_models:
        print(f"Skipping {output_path.name}: no models")
        return
    
    model_names = [name for _, name, _ in available_models]
    model_keys = [key for key, _, _ in available_models]
    col_labels = [col[2] for col in COLUMNS]
    
    # Build matrix of std deviations
    matrix = []
    for model_key in model_keys:
        results = runs.get(model_key, [])
        row = []
        for diag, sub_key, _ in COLUMNS:
            val = get_cell_std(results, diag, sub_key, metric)
            row.append(val if val is not None else np.nan)
        matrix.append(row)
    
    matrix = np.array(matrix)
    
    # Global normalization (lower std = better = green)
    global_max = np.nanmax(matrix)
    if global_max == 0 or np.isnan(global_max):
        global_max = 1
    norm_matrix = matrix / global_max
    
    n_rows = len(model_names)
    fig_height = max(3, 0.6 * n_rows + 1)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    
    im = ax.imshow(norm_matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(model_names)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(model_names, fontsize=11)
    
    for i in range(n_rows):
        for j in range(len(col_labels)):
            val = matrix[i, j]
            norm_val = norm_matrix[i, j] if not np.isnan(norm_matrix[i, j]) else 0.5
            
            if np.isnan(val):
                text = "—"
                color = "gray"
            else:
                if fmt == ".1f":
                    text = f"±{val:.1f}s"
                elif fmt == ".0f":
                    text = f"±{val/1000:.0f}k" if val >= 1000 else f"±{val:.0f}"
                else:
                    text = f"±{val:.2f}"
                color = "white" if norm_val > 0.5 else "black"
            
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    
    ax.axvline(x=2.5, color="black", linewidth=2)
    ax.axvline(x=6.5, color="black", linewidth=2)
    
    flat_count = sum(1 for k, _, m in available_models if m == "flat")
    rlm_count = sum(1 for k, _, m in available_models if m == "rlm")
    if flat_count > 0 and (rlm_count > 0 or any(m == "rlm_extended" for _, _, m in available_models)):
        ax.axhline(y=flat_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    if rlm_count > 0 and any(m == "rlm_extended" for _, _, m in available_models):
        ax.axhline(y=flat_count + rlm_count - 0.5, color="black", linewidth=1.5, linestyle="--")
    
    ax.text(1, -0.7, "Evidence Position", ha="center", fontsize=10, fontweight="bold")
    ax.text(4.5, -0.7, "Whitespace Noise", ha="center", fontsize=10, fontweight="bold")
    ax.text(8.5, -0.7, "Semantic Distractor", ha="center", fontsize=10, fontweight="bold")
    
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=25)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Std Dev (lower=more consistent)", fontsize=9)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_all_results()
    
    if not runs:
        print("No results found in baselines/")
        return
    
    print(f"Loaded {len(runs)} runs: {list(runs.keys())}")
    for key, results in runs.items():
        print(f"  {key}: {len(results)} cases")
    print()
    
    # Figure 1: Primary Score (OLD STYLE)
    plot_main_heatmap(runs, OUTPUT_DIR / "fig1_primary_score.png")
    
    # Figure 2: Wall Clock Time (absolute)
    plot_metric_heatmap(
        runs, "wall_clock_s",
        title="Figure 2: Wall Clock Time",
        subtitle="Absolute values (green=faster)",
        output_path=OUTPUT_DIR / "fig2_wall_clock.png",
        fmt=".1f",
        column_relative=False,
    )
    
    # Figure 3: Input Tokens (absolute)
    plot_metric_heatmap(
        runs, "input_tokens",
        title="Figure 3: Input Tokens",
        subtitle="Absolute values (green=fewer tokens)",
        output_path=OUTPUT_DIR / "fig3_input_tokens.png",
        fmt=".0f",
        column_relative=False,
    )
    
    # Figure 4: Total Cost (absolute)
    plot_metric_heatmap(
        runs, "total_cost",
        title="Figure 4: Total Cost (USD)",
        subtitle="Absolute values (green=cheaper)",
        output_path=OUTPUT_DIR / "fig4_total_cost.png",
        fmt="$",
        column_relative=False,
    )
    
    # Figure 5: Wall Clock Time Variance (std dev)
    plot_variance_heatmap(
        runs, "wall_clock_s",
        title="Figure 5: Wall Clock Time Variance",
        subtitle="Standard deviation (green=more consistent)",
        output_path=OUTPUT_DIR / "fig5_wall_clock_variance.png",
        fmt=".1f",
    )
    
    # Figure 6: Input Tokens Variance (std dev) - RLM only
    plot_variance_heatmap(
        runs, "input_tokens",
        title="Figure 6: Input Tokens Variance (RLM only)",
        subtitle="Standard deviation (green=more consistent)",
        output_path=OUTPUT_DIR / "fig6_input_tokens_variance.png",
        fmt=".0f",
        rlm_only=True,
    )
    
    print(f"\nAll plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
