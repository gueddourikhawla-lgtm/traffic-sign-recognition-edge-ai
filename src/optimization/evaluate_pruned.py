"""Evaluate the pruned baseline CNN on the official GTSRB test set."""

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import keras
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "pruned_baseline.h5"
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
PRUNING_HISTORY_PATH = PROJECT_ROOT / "results" / "pruning_training_history.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "pruned_metrics.json"

EXPECTED_TEST_IMAGES = 12630
NUM_CLASSES = 43
IMAGE_SIZE = (32, 32)
EVALUATION_BATCH_SIZE = 64
WARMUP_RUNS = 20
LATENCY_RUNS = 100


def verify_versions() -> None:
    if tf.__version__ != "2.15.1":
        raise RuntimeError(
            f"TensorFlow 2.15.1 is required; found {tf.__version__}."
        )
    if not keras.__version__.startswith("2.15"):
        raise RuntimeError(f"Keras 2.15 is required; found {keras.__version__}.")


def verify_required_paths() -> None:
    for path in (MODEL_PATH, TEST_LABELS_PATH, PRUNING_HISTORY_PATH):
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
                filename = row["Filename"]
                if not filename:
                    raise ValueError("GTSRB test labels contain an empty filename.")
                filenames.append(filename)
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
        try:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, IMAGE_SIZE)
        except cv2.error as error:
            raise RuntimeError(f"Could not preprocess test image {image_path}: {error}") from error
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


def load_pruning_metrics() -> dict[str, int | float]:
    try:
        history = json.loads(PRUNING_HISTORY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read pruning history {PRUNING_HISTORY_PATH}: {error}"
        ) from error
    if not isinstance(history, dict) or not isinstance(history.get("pruning"), dict):
        raise ValueError(
            f"Expected a pruning configuration object in {PRUNING_HISTORY_PATH}."
        )

    pruning = history["pruning"]
    required_fields = (
        "target_sparsity",
        "actual_kernel_sparsity",
        "actual_kernel_sparsity_percentage",
        "total_kernel_weights",
        "zero_kernel_weights",
    )
    missing_fields = [field for field in required_fields if field not in pruning]
    if missing_fields:
        raise ValueError(
            f"{PRUNING_HISTORY_PATH} is missing pruning metrics: {missing_fields}."
        )

    try:
        target_sparsity = float(pruning["target_sparsity"])
        actual_sparsity = float(pruning["actual_kernel_sparsity"])
        actual_percentage = float(pruning["actual_kernel_sparsity_percentage"])
        total_kernel_weights = int(pruning["total_kernel_weights"])
        zero_kernel_weights = int(pruning["zero_kernel_weights"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{PRUNING_HISTORY_PATH} contains invalid pruning metrics."
        ) from error

    if not all(
        math.isfinite(value)
        for value in (target_sparsity, actual_sparsity, actual_percentage)
    ):
        raise ValueError(f"{PRUNING_HISTORY_PATH} contains non-finite sparsity values.")
    if not 0.0 <= target_sparsity <= 1.0 or not 0.0 <= actual_sparsity <= 1.0:
        raise ValueError(f"{PRUNING_HISTORY_PATH} contains out-of-range sparsity.")
    if not math.isclose(
        actual_percentage,
        actual_sparsity * 100.0,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"Sparsity fraction and percentage disagree in {PRUNING_HISTORY_PATH}."
        )
    if total_kernel_weights <= 0 or not 0 <= zero_kernel_weights <= total_kernel_weights:
        raise ValueError(f"{PRUNING_HISTORY_PATH} contains invalid kernel counts.")
    if not math.isclose(
        actual_sparsity,
        zero_kernel_weights / total_kernel_weights,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"Sparsity and kernel counts disagree in {PRUNING_HISTORY_PATH}."
        )

    return {
        "target_sparsity": target_sparsity,
        "actual_kernel_sparsity": actual_sparsity,
        "actual_kernel_sparsity_percentage": actual_percentage,
        "total_kernel_weights": total_kernel_weights,
        "zero_kernel_weights": zero_kernel_weights,
    }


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


def write_metrics(metrics: dict[str, Any]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with OUTPUT_PATH.open("x", encoding="utf-8") as metrics_file:
            json.dump(metrics, metrics_file, indent=2, allow_nan=False)
            metrics_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing metrics file: {OUTPUT_PATH}"
        ) from error
    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"Could not save metrics to {OUTPUT_PATH}: {error}") from error


def main() -> None:
    verify_versions()
    verify_required_paths()
    x_test, y_test = load_test_data()
    pruning_metrics = load_pruning_metrics()

    try:
        with tf.device("/CPU:0"):
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as error:
        raise RuntimeError(f"Could not load pruned Keras model {MODEL_PATH}: {error}") from error

    if tuple(model.input_shape) != (None, 32, 32, 3):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}.")
    if tuple(model.output_shape) != (None, NUM_CLASSES):
        raise ValueError(f"Unexpected model output shape: {model.output_shape}.")

    predictions = np.empty(EXPECTED_TEST_IMAGES, dtype=np.int64)
    for batch_start in range(0, len(x_test), EVALUATION_BATCH_SIZE):
        batch_end = min(batch_start + EVALUATION_BATCH_SIZE, len(x_test))
        batch = x_test[batch_start:batch_end]
        try:
            with tf.device("/CPU:0"):
                output = model(batch, training=False).numpy()
        except Exception as error:
            raise RuntimeError(
                f"Inference failed for test image batch "
                f"[{batch_start}:{batch_end}]: {error}"
            ) from error
        expected_batch_shape = (batch_end - batch_start, NUM_CLASSES)
        if output.shape != expected_batch_shape:
            raise ValueError(
                f"Unexpected model output shape for test image batch "
                f"[{batch_start}:{batch_end}]: {output.shape}; "
                f"expected {expected_batch_shape}."
            )
        if not np.isfinite(output).all():
            raise ValueError(
                f"Non-finite model output for test image batch "
                f"[{batch_start}:{batch_end}]."
            )
        predictions[batch_start:batch_end] = np.argmax(output, axis=1)

    metrics: dict[str, Any] = calculate_metrics(y_test, predictions)
    model_size_bytes = MODEL_PATH.stat().st_size
    metrics.update(
        {
            "model": "pruned_baseline",
            "test_images": int(len(y_test)),
            "num_classes": NUM_CLASSES,
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_bytes / (1024 * 1024),
            "pruning": pruning_metrics,
        }
    )

    latency_input = x_test[0][np.newaxis, ...]

    def run_latency_inference() -> None:
        with tf.device("/CPU:0"):
            model(latency_input, training=False)

    latency = time_single_image(run_latency_inference)
    metrics["latency_ms_per_image"] = latency["mean_ms"]
    metrics["latency"] = {
        **latency,
        "device": "CPU",
        "input_image_index": 0,
        "method": "single-image Keras model inference",
    }
    metrics["evaluation_conditions"] = {
        "test_dataset": "GTSRB official final test set",
        "test_images": EXPECTED_TEST_IMAGES,
        "num_classes": NUM_CLASSES,
        "preprocessing": (
            "OpenCV BGR-to-RGB, resize to 32x32, float32 normalization to [0,1]"
        ),
        "latency_warmup_runs": WARMUP_RUNS,
        "latency_timed_runs": LATENCY_RUNS,
        "input_dtype": "float32",
    }

    write_metrics(metrics)

    print("Pruned CNN evaluation complete.")
    print(
        "Pruned baseline — "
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
    print(f"Model size: {metrics['model_size_mb']:.6f} MB")
    print(
        "Actual kernel sparsity: "
        f"{pruning_metrics['actual_kernel_sparsity_percentage']:.2f}%"
    )
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
