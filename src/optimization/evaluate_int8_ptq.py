"""Evaluate the fully quantized INT8 PTQ model on the official GTSRB test set."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "optimized_int8_ptq.tflite"
TEST_IMAGES_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "GTSRB_Final_Test_Images"
    / "GTSRB"
    / "Final_Test"
    / "Images"
)
TEST_LABELS_PATH = (
    PROJECT_ROOT / "dataset" / "GTSRB_Final_Test_GT" / "GT-final_test.csv"
)
FP32_METRICS_PATH = PROJECT_ROOT / "results" / "fp32_metrics_corrected.json"
FP16_METRICS_PATH = PROJECT_ROOT / "results" / "fp16_metrics.json"
INT8_QAT_METRICS_PATH = PROJECT_ROOT / "results" / "int8_qat_metrics.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "int8_ptq_metrics.json"

EXPECTED_TEST_IMAGES = 12630
NUM_CLASSES = 43
IMAGE_SIZE = (32, 32)
WARMUP_RUNS = 20
LATENCY_RUNS = 100
COMPARISON_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "model_size_mb",
    "latency_ms_per_image",
)


def verify_required_paths() -> None:
    required_paths = (
        MODEL_PATH,
        TEST_LABELS_PATH,
        FP32_METRICS_PATH,
        FP16_METRICS_PATH,
        INT8_QAT_METRICS_PATH,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    if not TEST_IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {TEST_IMAGES_DIR}")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing metrics file: {OUTPUT_PATH}"
        )


def load_test_data() -> tuple[np.ndarray, np.ndarray]:
    filenames: list[str] = []
    labels: list[int] = []
    try:
        with TEST_LABELS_PATH.open(newline="", encoding="utf-8-sig") as labels_file:
            reader = csv.DictReader(labels_file, delimiter=";")
            required_columns = {"Filename", "ClassId"}
            if not reader.fieldnames or not required_columns.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    f"Expected Filename and ClassId columns in {TEST_LABELS_PATH}."
                )
            for row in reader:
                filenames.append(row["Filename"])
                labels.append(int(row["ClassId"]))
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Could not read GTSRB test labels: {error}") from error

    if len(filenames) != EXPECTED_TEST_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TEST_IMAGES} official test labels, "
            f"found {len(filenames)}."
        )

    images: list[np.ndarray] = []
    for filename in filenames:
        image_path = TEST_IMAGES_DIR / filename
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Could not read test image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE)
        images.append(image.astype(np.float32) / 255.0)

    x_test = np.asarray(images, dtype=np.float32)
    y_test = np.asarray(labels, dtype=np.int64)
    if x_test.shape != (EXPECTED_TEST_IMAGES, 32, 32, 3):
        raise ValueError(f"Unexpected test image shape: {x_test.shape}.")
    if y_test.shape != (EXPECTED_TEST_IMAGES,):
        raise ValueError(f"Unexpected test label shape: {y_test.shape}.")
    if not np.isfinite(x_test).all():
        raise ValueError("Test images contain non-finite pixel values.")
    if np.any((x_test < 0.0) | (x_test > 1.0)):
        raise ValueError("Normalized test image values must be in [0, 1].")
    if np.any((y_test < 0) | (y_test >= NUM_CLASSES)):
        raise ValueError(f"Test labels must be in the range [0, {NUM_CLASSES - 1}].")
    if len(np.unique(y_test)) != NUM_CLASSES:
        raise ValueError(f"Expected test labels for all {NUM_CLASSES} classes.")
    return x_test, y_test


def validate_quantization(
    detail: dict[str, Any], tensor_name: str
) -> tuple[float, int]:
    parameters = detail["quantization_parameters"]
    scales = np.asarray(parameters["scales"], dtype=np.float64).reshape(-1)
    zero_points = np.asarray(parameters["zero_points"], dtype=np.int64).reshape(-1)
    if scales.size != 1 or zero_points.size != 1:
        raise ValueError(
            f"{tensor_name} requires one per-tensor scale and zero point; "
            f"got {scales.size} scales and {zero_points.size} zero points."
        )
    scale = float(scales[0])
    zero_point = int(zero_points[0])
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{tensor_name} has invalid quantization scale: {scale}.")
    if zero_point < -128 or zero_point > 127:
        raise ValueError(
            f"{tensor_name} zero point {zero_point} is outside the int8 range."
        )
    return scale, zero_point


def quantize_input(
    image: np.ndarray, scale: float, zero_point: int
) -> np.ndarray:
    quantized = np.rint(image / scale + zero_point)
    return np.clip(quantized, -128, 127).astype(np.int8)[np.newaxis, ...]


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)

    true_positives = np.diag(confusion).astype(np.float64)
    predicted_count = confusion.sum(axis=0)
    actual_count = confusion.sum(axis=1)
    precision = np.divide(
        true_positives,
        predicted_count,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positives,
        actual_count,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=actual_count != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=(precision + recall) != 0,
    )
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
    }


def time_single_image(
    run_inference: Callable[[], None],
) -> dict[str, float | int]:
    for _ in range(WARMUP_RUNS):
        run_inference()

    durations_ms = np.empty(LATENCY_RUNS, dtype=np.float64)
    for index in range(LATENCY_RUNS):
        start = time.perf_counter_ns()
        run_inference()
        durations_ms[index] = (time.perf_counter_ns() - start) / 1_000_000.0
    return {
        "mean_ms": float(np.mean(durations_ms)),
        "median_ms": float(np.median(durations_ms)),
        "p95_ms": float(np.percentile(durations_ms, 95)),
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": LATENCY_RUNS,
    }


def read_reference_metrics(
    path: Path, nested_key: str | None = None
) -> dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read reference metrics {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    if nested_key is not None:
        if nested_key not in data or not isinstance(data[nested_key], dict):
            raise ValueError(
                f"Expected a '{nested_key}' metrics object in {path}."
            )
        data = data[nested_key]

    missing = [metric for metric in COMPARISON_METRICS if metric not in data]
    if missing:
        raise ValueError(f"{path} is missing comparison metrics: {missing}.")
    metrics: dict[str, float] = {}
    for key in COMPARISON_METRICS:
        try:
            value = float(data[key])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path} has an invalid {key} value.") from error
        if not np.isfinite(value):
            raise ValueError(f"{path} has a non-finite {key} value.")
        metrics[key] = value
    return metrics


def write_metrics(metrics: dict[str, Any]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with OUTPUT_PATH.open("x", encoding="utf-8") as metrics_file:
            json.dump(metrics, metrics_file, indent=2)
            metrics_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing metrics file: {OUTPUT_PATH}"
        ) from error
    except OSError as error:
        raise RuntimeError(f"Could not save metrics to {OUTPUT_PATH}: {error}") from error


def main() -> None:
    verify_required_paths()
    x_test, y_test = load_test_data()
    reference_metrics = {
        "fp32_corrected": read_reference_metrics(FP32_METRICS_PATH),
        "fp16": read_reference_metrics(FP16_METRICS_PATH),
        "int8_qat": read_reference_metrics(
            INT8_QAT_METRICS_PATH, nested_key="int8_qat"
        ),
    }

    try:
        interpreter = tf.lite.Interpreter(
            model_path=str(MODEL_PATH),
            num_threads=1,
        )
        interpreter.allocate_tensors()
    except Exception as error:
        raise RuntimeError(
            f"Could not load INT8 PTQ TFLite model {MODEL_PATH}: {error}"
        ) from error

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise ValueError("Expected one TFLite input tensor and one output tensor.")
    input_detail = input_details[0]
    output_detail = output_details[0]
    if tuple(input_detail["shape"]) != (1, 32, 32, 3):
        raise ValueError(
            f"Unexpected TFLite input shape: {tuple(input_detail['shape'])}."
        )
    if tuple(output_detail["shape"]) != (1, NUM_CLASSES):
        raise ValueError(
            f"Unexpected TFLite output shape: {tuple(output_detail['shape'])}."
        )
    if input_detail["dtype"] != np.int8:
        raise ValueError(
            f"Expected INT8 TFLite input, got {input_detail['dtype']}."
        )
    if output_detail["dtype"] != np.int8:
        raise ValueError(
            f"Expected INT8 TFLite output, got {output_detail['dtype']}."
        )

    input_scale, input_zero_point = validate_quantization(input_detail, "Input")
    output_scale, output_zero_point = validate_quantization(output_detail, "Output")

    predictions = np.empty(EXPECTED_TEST_IMAGES, dtype=np.int64)
    for index, image in enumerate(x_test):
        quantized_image = quantize_input(image, input_scale, input_zero_point)
        interpreter.set_tensor(input_detail["index"], quantized_image)
        interpreter.invoke()
        quantized_output = interpreter.get_tensor(output_detail["index"])
        if quantized_output.shape != (1, NUM_CLASSES):
            raise ValueError(
                f"Unexpected model output shape during inference: "
                f"{quantized_output.shape}."
            )
        dequantized_output = (
            quantized_output.astype(np.float32) - output_zero_point
        ) * output_scale
        if not np.isfinite(dequantized_output).all():
            raise ValueError(
                f"Non-finite dequantized prediction for test image index {index}."
            )
        predictions[index] = int(np.argmax(dequantized_output[0]))

    metrics = calculate_metrics(y_test, predictions)
    model_size_bytes = MODEL_PATH.stat().st_size
    metrics.update(
        {
            "model": "optimized_int8_ptq",
            "test_images": int(len(y_test)),
            "num_classes": NUM_CLASSES,
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_bytes / (1024 * 1024),
        }
    )

    latency_input = quantize_input(x_test[0], input_scale, input_zero_point)

    def run_latency_inference() -> None:
        interpreter.set_tensor(input_detail["index"], latency_input)
        interpreter.invoke()
        interpreter.get_tensor(output_detail["index"])

    latency = time_single_image(run_latency_inference)
    metrics["latency_ms_per_image"] = latency["mean_ms"]
    metrics["latency"] = {
        **latency,
        "device": "CPU",
        "input_image_index": 0,
        "method": "single-image TFLite Interpreter invoke with num_threads=1",
    }
    metrics["preprocessing"] = (
        "OpenCV BGR-to-RGB, resize to 32x32, float32 normalization to [0,1], "
        "then INT8 quantization using model input scale and zero point"
    )
    metrics["input_quantization"] = {
        "dtype": "int8",
        "scale": input_scale,
        "zero_point": input_zero_point,
    }
    metrics["output_quantization"] = {
        "dtype": "int8",
        "scale": output_scale,
        "zero_point": output_zero_point,
        "dequantization": "(int8_value - zero_point) * scale",
    }

    comparisons: dict[str, Any] = {}
    for name, reference in reference_metrics.items():
        comparisons[name] = {
            "reference_metrics": reference,
            "int8_ptq_minus_reference": {
                metric: metrics[metric] - reference[metric]
                for metric in COMPARISON_METRICS
            },
        }

    report = {
        "int8_ptq": metrics,
        "comparisons": comparisons,
        "evaluation_conditions": {
            "test_dataset": "GTSRB official final test set",
            "test_images": EXPECTED_TEST_IMAGES,
            "num_classes": NUM_CLASSES,
            "latency_warmup_runs": WARMUP_RUNS,
            "latency_timed_runs": LATENCY_RUNS,
        },
    }
    write_metrics(report)

    print("INT8 PTQ evaluation complete.")
    print(
        "INT8 PTQ — "
        f"Accuracy: {metrics['accuracy']:.6f}, "
        f"Precision macro: {metrics['precision_macro']:.6f}, "
        f"Recall macro: {metrics['recall_macro']:.6f}, "
        f"F1 macro: {metrics['f1_macro']:.6f}"
    )
    print(
        "Latency CPU — "
        f"mean: {latency['mean_ms']:.6f} ms, "
        f"median: {latency['median_ms']:.6f} ms, "
        f"p95: {latency['p95_ms']:.6f} ms"
    )
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()