"""Evaluate FP32 and FP16-weight TFLite models on the official GTSRB test set."""

import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[2]
TEST_IMAGES = (
    BASE_DIR
    / "dataset"
    / "GTSRB_Final_Test_Images"
    / "GTSRB"
    / "Final_Test"
    / "Images"
)
TEST_LABELS = (
    BASE_DIR / "dataset" / "GTSRB_Final_Test_GT" / "GT-final_test.csv"
)
FP32_MODEL = BASE_DIR / "models" / "baseline_fp32.keras"
FP16_MODEL = BASE_DIR / "models" / "optimized_fp16.tflite"
RESULTS_DIR = BASE_DIR / "results"
FP32_METRICS_PATH = RESULTS_DIR / "fp32_metrics_corrected.json"
FP16_METRICS_PATH = RESULTS_DIR / "fp16_metrics.json"
COMPARISON_PATH = RESULTS_DIR / "fp32_vs_fp16.json"
PUBLISHED_BASELINE_PATH = RESULTS_DIR / "baseline_metrics.json"

NUM_CLASSES = 43
IMAGE_SIZE = (32, 32)
WARMUP_RUNS = 20
LATENCY_RUNS = 100


def load_test_data() -> tuple[np.ndarray, np.ndarray]:
    if not TEST_LABELS.is_file():
        raise FileNotFoundError(f"Test labels not found: {TEST_LABELS}")
    if not TEST_IMAGES.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {TEST_IMAGES}")

    filenames: list[str] = []
    labels: list[int] = []
    with TEST_LABELS.open(newline="", encoding="utf-8-sig") as label_file:
        reader = csv.DictReader(label_file, delimiter=";")
        if not reader.fieldnames or not {"Filename", "ClassId"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Expected Filename and ClassId columns in {TEST_LABELS}."
            )
        for row in reader:
            filenames.append(row["Filename"])
            labels.append(int(row["ClassId"]))

    if not filenames:
        raise ValueError(f"No test samples found in {TEST_LABELS}.")

    images: list[np.ndarray] = []
    for filename in filenames:
        image_path = TEST_IMAGES / filename
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Could not read test image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE)
        images.append(image.astype(np.float32) / 255.0)

    x_test = np.asarray(images, dtype=np.float32)
    y_test = np.asarray(labels, dtype=np.int64)
    if x_test.shape != (len(labels), 32, 32, 3):
        raise ValueError(f"Unexpected test image array shape: {x_test.shape}")
    if np.any((y_test < 0) | (y_test >= NUM_CLASSES)):
        raise ValueError(f"Test labels must be in the range [0, {NUM_CLASSES - 1}].")
    if len(np.unique(y_test)) != NUM_CLASSES:
        raise ValueError(
            f"Expected labels for all {NUM_CLASSES} classes; "
            f"found {len(np.unique(y_test))}."
        )
    return x_test, y_test


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, model_path: Path
) -> dict[str, Any]:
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
        2 * precision * recall,
        precision + recall,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=(precision + recall) != 0,
    )

    return {
        "model": model_name,
        "test_images": int(len(y_true)),
        "num_classes": NUM_CLASSES,
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "model_size_mb": model_path.stat().st_size / (1024 * 1024),
    }


def time_single_image(
    run_inference: Any, image: np.ndarray
) -> tuple[float, dict[str, float]]:
    sample = image[np.newaxis, ...]
    for _ in range(WARMUP_RUNS):
        run_inference(sample)

    durations_ms = np.empty(LATENCY_RUNS, dtype=np.float64)
    for index in range(LATENCY_RUNS):
        start = time.perf_counter_ns()
        run_inference(sample)
        durations_ms[index] = (time.perf_counter_ns() - start) / 1_000_000

    return float(np.mean(durations_ms)), {
        "median_ms": float(np.median(durations_ms)),
        "p95_ms": float(np.percentile(durations_ms, 95)),
        "runs": LATENCY_RUNS,
        "warmup_runs": WARMUP_RUNS,
    }


def write_json_no_overwrite(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as output_file:
        json.dump(data, output_file, indent=2)
        output_file.write("\n")


def main() -> None:
    for required_file in (FP32_MODEL, FP16_MODEL, PUBLISHED_BASELINE_PATH):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required file not found: {required_file}")
    for output_path in (FP32_METRICS_PATH, FP16_METRICS_PATH, COMPARISON_PATH):
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing results file: {output_path}"
            )

    published_baseline = json.loads(
        PUBLISHED_BASELINE_PATH.read_text(encoding="utf-8")
    )
    x_test, y_test = load_test_data()
    fp32_model = tf.keras.models.load_model(FP32_MODEL)
    if len(fp32_model.inputs) != 1 or tuple(fp32_model.input_shape[1:]) != (
        32,
        32,
        3,
    ):
        raise ValueError(
            "Expected one FP32 model input with shape (32, 32, 3); "
            f"got {fp32_model.input_shape}."
        )
    if len(fp32_model.outputs) != 1 or fp32_model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"Expected one FP32 output with {NUM_CLASSES} classes; "
            f"got {fp32_model.output_shape}."
        )

    interpreter = tf.lite.Interpreter(model_path=str(FP16_MODEL))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise ValueError("Expected a single-input, single-output TFLite model.")
    if tuple(input_details[0]["shape"]) != (1, 32, 32, 3):
        raise ValueError(
            "Unexpected TFLite input shape: "
            f"{tuple(input_details[0]['shape'])}."
        )
    if input_details[0]["dtype"] != np.float32:
        raise ValueError(
            "TFLite model must accept normalized float32 inputs; "
            f"got {input_details[0]['dtype']}."
        )
    output_shape = tuple(output_details[0]["shape"])
    if output_shape not in ((1, NUM_CLASSES), (1, 1, 1, NUM_CLASSES)):
        raise ValueError(f"Unexpected TFLite output shape: {output_shape}.")

    fp32_predictions = np.empty(len(y_test), dtype=np.int64)
    fp16_predictions = np.empty(len(y_test), dtype=np.int64)
    for index, image in enumerate(x_test):
        sample = image[np.newaxis, ...]
        with tf.device("/CPU:0"):
            fp32_output = fp32_model(sample, training=False).numpy().reshape(-1)
        if fp32_output.shape != (NUM_CLASSES,):
            raise ValueError(
                f"FP32 prediction must contain {NUM_CLASSES} classes; "
                f"got shape {fp32_output.shape}."
            )
        fp32_predictions[index] = int(np.argmax(fp32_output))

        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"]).reshape(-1)
        if output.shape != (NUM_CLASSES,):
            raise ValueError(
                f"TFLite prediction must contain {NUM_CLASSES} classes; "
                f"got shape {output.shape}."
            )
        fp16_predictions[index] = int(np.argmax(output))

    def run_fp32(sample: np.ndarray) -> None:
        with tf.device("/CPU:0"):
            fp32_model(sample, training=False).numpy()

    def run_fp16(sample: np.ndarray) -> None:
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
        interpreter.get_tensor(output_details[0]["index"])

    fp32_latency, fp32_timing = time_single_image(run_fp32, x_test[0])
    fp16_latency, fp16_timing = time_single_image(run_fp16, x_test[0])

    fp32_metrics = calculate_metrics(y_test, fp32_predictions, "baseline_fp32", FP32_MODEL)
    fp32_metrics["latency_ms_per_image"] = fp32_latency
    fp16_metrics = calculate_metrics(
        y_test, fp16_predictions, "optimized_fp16", FP16_MODEL
    )
    fp16_metrics["latency_ms_per_image"] = fp16_latency

    conditions = {
        "test_dataset": "GTSRB official final test set",
        "test_images": int(len(y_test)),
        "class_ids": list(range(NUM_CLASSES)),
        "preprocessing": (
            "OpenCV BGR-to-RGB, resize to 32x32, convert to float32, divide by 255"
        ),
        "latency_method": (
            "single-image CPU inference on the first test image; perf_counter_ns; "
            "mean over timed runs after warm-up; FP32 Keras call and FP16 TFLite "
            "interpreter invoke on the same host"
        ),
        "latency_runs": LATENCY_RUNS,
        "warmup_runs": WARMUP_RUNS,
        "fp32_latency_distribution_ms": fp32_timing,
        "fp16_latency_distribution_ms": fp16_timing,
        "tflite_input_dtype": str(input_details[0]["dtype"]),
        "tflite_output_dtype": str(output_details[0]["dtype"]),
        "quantization_note": (
            "The converter stores eligible weights in float16. TFLite CPU "
            "operators may execute in float32; weight storage precision alone "
            "does not establish inference computation precision."
        ),
    }
    fp32_metrics["evaluation_conditions"] = conditions
    fp16_metrics["evaluation_conditions"] = conditions

    comparison: dict[str, Any] = {
        "fp32_corrected": fp32_metrics,
        "fp16": fp16_metrics,
        "published_fp32_baseline_reference": published_baseline,
        "comparison_note": (
            "The corrected FP32 and FP16 measurements use identical normalized "
            "test data and test labels. Published baseline metrics are included "
            "as a reference and were not overwritten."
        ),
        "metric_deltas_fp16_minus_fp32": {
            metric: fp16_metrics[metric] - fp32_metrics[metric]
            for metric in (
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "model_size_mb",
                "latency_ms_per_image",
            )
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json_no_overwrite(FP32_METRICS_PATH, fp32_metrics)
    write_json_no_overwrite(FP16_METRICS_PATH, fp16_metrics)
    write_json_no_overwrite(COMPARISON_PATH, comparison)

    print(json.dumps(comparison, indent=2))
    print(f"Corrected FP32 metrics saved to: {FP32_METRICS_PATH}")
    print(f"FP16 metrics saved to: {FP16_METRICS_PATH}")
    print(f"Comparison saved to: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
