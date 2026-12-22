"""Create a final comparison report for the evaluated Traffic Sign models."""

import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "final_model_comparison.json"

MODEL_SOURCES = (
    {
        "name": "FP32 corrected",
        "path": RESULTS_DIR / "fp32_metrics_corrected.json",
        "section": None,
        "latency_distribution": "fp32_latency_distribution_ms",
    },
    {
        "name": "FP16",
        "path": RESULTS_DIR / "fp16_metrics.json",
        "section": None,
        "latency_distribution": "fp16_latency_distribution_ms",
    },
    {
        "name": "INT8 PTQ",
        "path": RESULTS_DIR / "int8_ptq_metrics.json",
        "section": "int8_ptq",
        "latency_distribution": None,
    },
    {
        "name": "INT8 QAT",
        "path": RESULTS_DIR / "int8_qat_metrics.json",
        "section": "int8_qat",
        "latency_distribution": None,
    },
)

METRIC_KEYS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "model_size_mb",
)
LATENCY_KEYS = ("mean_ms", "median_ms", "p95_ms")
LATENCY_COMPARISON_NOTE = (
    "Latency comparisons should be interpreted in the context of runtime, "
    "hardware, delegates, thread count, batch size, warm-up, and measurement "
    "method. The models were evaluated through different runtimes/APIs, so "
    "latency values are not necessarily directly comparable."
)


def load_json(path: Path) -> dict[str, Any]:
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read metrics file {path}: {error}") from error
    if not isinstance(contents, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return contents


def extract_model_metrics(source: dict[str, Any]) -> dict[str, Any]:
    path: Path = source["path"]
    report = load_json(path)
    section = source["section"]
    if section is not None:
        if section not in report or not isinstance(report[section], dict):
            raise ValueError(f"Expected a '{section}' metrics object in {path}.")
        metrics = report[section]
    else:
        metrics = report

    missing = [key for key in METRIC_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"{path} is missing required metrics: {missing}.")

    values: dict[str, float] = {}
    for key in METRIC_KEYS:
        try:
            value = float(metrics[key])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path} contains an invalid {key} value.") from error
        if not np.isfinite(value):
            raise ValueError(f"{path} contains a non-finite {key} value.")
        values[key] = value
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        if not 0.0 <= values[key] <= 1.0:
            raise ValueError(f"{path} contains an out-of-range {key} value.")
    if values["model_size_mb"] <= 0.0:
        raise ValueError(f"{path} contains a non-positive model size.")

    latency_record = metrics.get("latency")
    if not isinstance(latency_record, dict):
        latency_record = {}
    latency_mean = metrics.get("latency_ms_per_image", latency_record.get("mean_ms"))
    if latency_mean is None:
        raise ValueError(f"{path} is missing mean latency information.")

    latency_distribution = latency_record
    if not all(key in latency_distribution for key in LATENCY_KEYS):
        conditions = metrics.get("evaluation_conditions", {})
        distribution_key = source["latency_distribution"]
        if (
            distribution_key is not None
            and isinstance(conditions, dict)
            and isinstance(conditions.get(distribution_key), dict)
        ):
            latency_distribution = conditions[distribution_key]
    missing_latency = [
        key for key in ("median_ms", "p95_ms") if key not in latency_distribution
    ]
    if missing_latency:
        raise ValueError(
            f"{path} is missing latency statistics: {missing_latency}."
        )

    latency = {"mean_ms": latency_mean}
    for key in LATENCY_KEYS[1:]:
        latency[key] = latency_distribution[key]
    for key, value in latency.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path} contains an invalid latency {key}.") from error
        if not np.isfinite(numeric_value) or numeric_value < 0.0:
            raise ValueError(f"{path} contains invalid latency {key}: {value}.")
        latency[key] = numeric_value

    conditions = metrics.get("evaluation_conditions", {})
    if not isinstance(conditions, dict):
        conditions = {}
    latency_conditions = metrics.get("latency", {})
    if not isinstance(latency_conditions, dict):
        latency_conditions = {}
    measurement = {
        key: latency_conditions[key]
        for key in ("device", "method", "warmup_runs", "timed_runs")
        if key in latency_conditions
    }
    if "latency_method" in conditions:
        measurement["method"] = conditions["latency_method"]
    if "warmup_runs" in conditions:
        measurement["warmup_runs"] = conditions["warmup_runs"]
    if "latency_runs" in conditions:
        measurement["timed_runs"] = conditions["latency_runs"]

    return {
        "model": source["name"],
        **values,
        "latency": latency,
        "latency_measurement": measurement,
    }


def build_comparison(models: list[dict[str, Any]]) -> dict[str, Any]:
    fp32 = next(model for model in models if model["model"] == "FP32 corrected")
    fp32_size = fp32["model_size_mb"]
    fp32_accuracy = fp32["accuracy"]

    for model in models:
        model["size_reduction_percent_vs_fp32"] = (
            (fp32_size - model["model_size_mb"]) / fp32_size * 100.0
        )
        model["accuracy_difference_percentage_points_vs_fp32"] = (
            model["accuracy"] - fp32_accuracy
        ) * 100.0

    highest_accuracy = max(models, key=lambda model: model["accuracy"])
    smallest_model = min(models, key=lambda model: model["model_size_mb"])
    return {
        "models": models,
        "relative_to_fp32_corrected": {
            "baseline_model": "FP32 corrected",
            "size_reduction_definition": (
                "(FP32 model size - model size) / FP32 model size * 100"
            ),
            "accuracy_difference_definition": (
                "(model accuracy - FP32 accuracy) * 100 percentage points"
            ),
        },
        "highest_accuracy_model": highest_accuracy["model"],
        "smallest_model": smallest_model["model"],
        "latency_comparison_note": LATENCY_COMPARISON_NOTE,
    }


def write_report(report: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with OUTPUT_PATH.open("x", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)
            report_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing comparison report: {OUTPUT_PATH}"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Could not save final comparison report to {OUTPUT_PATH}: {error}"
        ) from error


def print_summary(report: dict[str, Any]) -> None:
    headers = (
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Size MB",
        "Size reduction",
        "Accuracy delta (pp)",
        "Latency mean / median / p95 ms",
    )
    rows = []
    for model in report["models"]:
        latency = model["latency"]
        rows.append(
            (
                model["model"],
                f"{model['accuracy']:.6f}",
                f"{model['precision_macro']:.6f}",
                f"{model['recall_macro']:.6f}",
                f"{model['f1_macro']:.6f}",
                f"{model['model_size_mb']:.6f}",
                f"{model['size_reduction_percent_vs_fp32']:.2f}%",
                f"{model['accuracy_difference_percentage_points_vs_fp32']:+.3f}",
                (
                    f"{latency['mean_ms']:.4f} / "
                    f"{latency['median_ms']:.4f} / {latency['p95_ms']:.4f}"
                ),
            )
        )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print(" | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[index].ljust(widths[index]) for index in range(len(row))))
    print(f"\nHighest accuracy: {report['highest_accuracy_model']}")
    print(f"Smallest model: {report['smallest_model']}")
    print(f"Note: {report['latency_comparison_note']}")
    print(f"JSON report saved to: {OUTPUT_PATH}")


def main() -> None:
    for source in MODEL_SOURCES:
        if not source["path"].is_file():
            raise FileNotFoundError(f"Required metrics file not found: {source['path']}")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing comparison report: {OUTPUT_PATH}"
        )

    models = [extract_model_metrics(source) for source in MODEL_SOURCES]
    report = build_comparison(models)
    write_report(report)
    print_summary(report)


if __name__ == "__main__":
    main()
