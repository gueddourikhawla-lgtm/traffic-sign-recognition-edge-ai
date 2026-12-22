"""Generate comparison charts from results/final_model_comparison.json."""

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "results" / "final_model_comparison.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "graphs"

REQUIRED_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "model_size_mb",
    "latency",
    "size_reduction_percent_vs_fp32",
    "accuracy_difference_percentage_points_vs_fp32",
)
LATENCY_METRICS = ("mean_ms", "median_ms", "p95_ms")
MODEL_COLORS = ("#64748B", "#2563EB", "#E58B24", "#159D79")
METRIC_COLORS = {
    "Precision": "#2563EB",
    "Recall": "#159D79",
    "F1-score": "#E58B24",
}


def load_comparison() -> list[dict[str, Any]]:
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Comparison JSON not found: {SOURCE_PATH}")
    try:
        comparison = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read comparison JSON: {error}") from error

    if not isinstance(comparison, dict) or not isinstance(comparison.get("models"), list):
        raise ValueError("Comparison JSON must contain a 'models' list.")
    models = comparison["models"]
    if len(models) != 4:
        raise ValueError(f"Expected four model entries, found {len(models)}.")

    names: set[str] = set()
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise ValueError(f"Model entry {index} must be a JSON object.")
        missing = [key for key in REQUIRED_METRICS if key not in model]
        if missing:
            raise ValueError(f"Model entry {index} is missing metrics: {missing}.")
        name = model.get("model")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Model entry {index} has an invalid model name.")
        if name in names:
            raise ValueError(f"Duplicate model name in comparison JSON: {name}.")
        names.add(name)

        for key in REQUIRED_METRICS:
            if key == "latency":
                latency = model[key]
                if not isinstance(latency, dict):
                    raise ValueError(f"{name} has invalid latency data.")
                missing_latency = [
                    metric for metric in LATENCY_METRICS if metric not in latency
                ]
                if missing_latency:
                    raise ValueError(
                        f"{name} latency data is missing {missing_latency}."
                    )
                values = latency.values()
            else:
                values = (model[key],)
            for value in values:
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{name} contains a non-finite {key} value.")

    return models


def _model_legend(names: list[str], colors: list[str]) -> list[Patch]:
    return [
        Patch(facecolor=color, label=name)
        for name, color in zip(names, colors)
    ]


def _save_figure(figure: plt.Figure, filename: str) -> Path:
    output_path = OUTPUT_DIR / filename
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_accuracy(models: list[dict[str, Any]], colors: list[str]) -> Path:
    names = [model["model"] for model in models]
    values = [float(model["accuracy"]) for model in models]
    lower = max(0.0, min(values) - 0.02)
    upper = min(1.0, max(values) + 0.015)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    bars = axis.bar(names, values, color=colors, width=0.66)
    axis.set_ylim(lower, upper)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.set_title("Traffic Sign Classification Accuracy", weight="bold", pad=14)
    axis.set_ylabel(f"Accuracy (zoomed axis; starts at {lower:.1%})")
    axis.set_xlabel("Model")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(
        handles=_model_legend(names, colors),
        title="Model",
        frameon=False,
        loc="lower right",
    )
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.2%}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            weight="bold",
        )
    figure.text(
        0.01,
        0.01,
        "Note: The y-axis is truncated to make small differences visible.",
        fontsize=8,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return _save_figure(figure, "accuracy_comparison.png")


def plot_precision_recall_f1(
    models: list[dict[str, Any]], colors: list[str]
) -> Path:
    names = [model["model"] for model in models]
    metric_fields = (
        ("Precision", "precision_macro"),
        ("Recall", "recall_macro"),
        ("F1-score", "f1_macro"),
    )
    x_positions = list(range(len(models)))
    bar_width = 0.23
    all_values = [
        float(model[field])
        for model in models
        for _, field in metric_fields
    ]
    lower = max(0.0, min(all_values) - 0.025)
    upper = min(1.0, max(all_values) + 0.02)

    figure, axis = plt.subplots(figsize=(10, 5.8))
    for metric_index, (metric_name, field) in enumerate(metric_fields):
        offsets = [
            (metric_index - 1) * bar_width + position
            for position in x_positions
        ]
        bars = axis.bar(
            offsets,
            [float(model[field]) for model in models],
            width=bar_width,
            color=METRIC_COLORS[metric_name],
            label=metric_name,
        )
        for bar, model in zip(bars, models):
            value = float(model[field])
            axis.annotate(
                f"{value:.2%}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                rotation=90,
            )

    axis.set_xticks(x_positions, names)
    axis.set_ylim(lower, upper)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.set_title("Macro Precision, Recall and F1-score", weight="bold", pad=14)
    axis.set_ylabel(f"Score (zoomed axis; starts at {lower:.1%})")
    axis.set_xlabel("Model")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(title="Metric", frameon=False, ncol=3, loc="upper left")
    figure.text(
        0.01,
        0.01,
        "Note: The y-axis is truncated; value labels show the original scores.",
        fontsize=8,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return _save_figure(figure, "precision_recall_f1_comparison.png")


def plot_model_size(models: list[dict[str, Any]], colors: list[str]) -> Path:
    names = [model["model"] for model in models]
    values = [float(model["model_size_mb"]) for model in models]

    figure, axis = plt.subplots(figsize=(9, 5.5))
    bars = axis.bar(names, values, color=colors, width=0.66)
    axis.set_ylim(0, max(values) * 1.22)
    axis.set_title("Model Storage Size", weight="bold", pad=14)
    axis.set_ylabel("Model size (MB)")
    axis.set_xlabel("Model")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(
        handles=_model_legend(names, colors),
        title="Model",
        frameon=False,
        loc="upper right",
    )
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.3f} MB",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            weight="bold",
        )
    figure.tight_layout()
    return _save_figure(figure, "model_size_comparison.png")


def plot_latency(models: list[dict[str, Any]]) -> Path:
    names = [model["model"] for model in models]
    statistic_labels = (
        ("Mean", "mean_ms", "o", "#2563EB"),
        ("Median", "median_ms", "s", "#159D79"),
        ("P95", "p95_ms", "^", "#E58B24"),
    )
    positions = list(range(len(models)))
    offsets = (-0.18, 0.0, 0.18)
    all_values = [
        float(model["latency"][key])
        for model in models
        for _, key, _, _ in statistic_labels
    ]
    if min(all_values) <= 0.0:
        raise ValueError("Latency values must be positive for the logarithmic chart.")

    figure, axis = plt.subplots(figsize=(10, 6))
    for statistic_index, (label, key, marker, color) in enumerate(statistic_labels):
        x_values = [
            position + offsets[statistic_index] for position in positions
        ]
        y_values = [float(model["latency"][key]) for model in models]
        axis.plot(
            x_values,
            y_values,
            marker=marker,
            linestyle="-",
            linewidth=1.8,
            markersize=7,
            color=color,
            label=label,
        )
        for x_value, y_value in zip(x_values, y_values):
            axis.annotate(
                f"{y_value:.3g}",
                (x_value, y_value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=color,
            )

    axis.set_xticks(positions, names)
    axis.set_yscale("log")
    axis.set_ylim(min(all_values) / 2.0, max(all_values) * 2.0)
    axis.set_title("Single-image Inference Latency", weight="bold", pad=14)
    axis.set_ylabel("Latency (ms, logarithmic scale)")
    axis.set_xlabel("Model")
    axis.grid(axis="y", which="both", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(title="Statistic", frameon=False, ncol=3, loc="upper left")
    figure.text(
        0.01,
        0.01,
        (
            "Measurements used different runtimes/APIs and may differ in hardware, "
            "delegates and thread settings; they are not necessarily directly comparable."
        ),
        fontsize=8,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return _save_figure(figure, "latency_comparison.png")


def plot_optimization_summary(
    models: list[dict[str, Any]], colors: list[str]
) -> Path:
    names = [model["model"] for model in models]
    size_reductions = [
        float(model["size_reduction_percent_vs_fp32"]) for model in models
    ]
    accuracy_differences = [
        float(model["accuracy_difference_percentage_points_vs_fp32"])
        for model in models
    ]

    figure, (size_axis, accuracy_axis) = plt.subplots(
        1, 2, figsize=(12, 5.7), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    size_bars = size_axis.bar(names, size_reductions, color=colors, width=0.66)
    size_axis.set_ylim(
        min(0.0, min(size_reductions) - 2.0),
        max(size_reductions) + max(3.0, max(size_reductions) * 0.08),
    )
    size_axis.set_title("Model Size Reduction", weight="bold")
    size_axis.set_ylabel("Reduction relative to FP32 (%)")
    size_axis.set_xlabel("Model")
    size_axis.grid(axis="y", alpha=0.25)
    size_axis.set_axisbelow(True)
    size_axis.legend(
        handles=_model_legend(names, colors),
        title="Model",
        frameon=False,
        loc="upper left",
    )
    for bar, value in zip(size_bars, size_reductions):
        size_axis.annotate(
            f"{value:.2f}%",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    difference_colors = [
        "#159D79" if value >= 0.0 else "#D14A61"
        for value in accuracy_differences
    ]
    accuracy_bars = accuracy_axis.bar(
        names, accuracy_differences, color=difference_colors, width=0.66
    )
    lower = min(0.0, min(accuracy_differences) - 0.25)
    upper = max(0.0, max(accuracy_differences) + 0.35)
    accuracy_axis.set_ylim(lower, upper)
    accuracy_axis.axhline(0.0, color="#334155", linewidth=1)
    accuracy_axis.set_title("Accuracy Difference vs FP32", weight="bold")
    accuracy_axis.set_ylabel("Difference (percentage points)")
    accuracy_axis.set_xlabel("Model")
    accuracy_axis.grid(axis="y", alpha=0.25)
    accuracy_axis.set_axisbelow(True)
    accuracy_axis.legend(
        handles=[
            Patch(facecolor="#159D79", label="Improvement / no loss"),
            Patch(facecolor="#D14A61", label="Accuracy loss"),
        ],
        frameon=False,
        loc="upper left",
    )
    for bar, value in zip(accuracy_bars, accuracy_differences):
        offset = 5 if value >= 0 else -14
        accuracy_axis.annotate(
            f"{value:+.3f} pp",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    figure.suptitle("Optimization Impact Relative to Corrected FP32", weight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(figure, "optimization_summary.png")


def main() -> None:
    models = load_comparison()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    colors = [MODEL_COLORS[index % len(MODEL_COLORS)] for index in range(len(models))]

    generated_paths = [
        plot_accuracy(models, colors),
        plot_precision_recall_f1(models, colors),
        plot_model_size(models, colors),
        plot_latency(models),
        plot_optimization_summary(models, colors),
    ]
    print("Generated comparison graphs:")
    for path in generated_paths:
        print(path)


if __name__ == "__main__":
    main()
