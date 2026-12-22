"""Compare predictions before and after transferring CNN weights to Keras 2.15."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_ARCHIVE = PROJECT_ROOT / "models" / "baseline_qat_weights.npz"
REFERENCE_ARCHIVE = PROJECT_ROOT / "results" / "baseline_reference_predictions.npz"
REPORT_PATH = PROJECT_ROOT / "results" / "qat_transfer_validation.json"

WEIGHT_ARRAY_COUNT = 10
EXPECTED_INPUT_SHAPE = (100, 32, 32, 3)
EXPECTED_PREDICTION_SHAPE = (100, 43)
EXPECTED_MODEL_INPUT_SHAPE = (None, 32, 32, 3)
EXPECTED_MODEL_OUTPUT_SHAPE = (None, 43)
EXPECTED_PARAMETER_COUNT = 361067
ALLCLOSE_RTOL = 1e-4
ALLCLOSE_ATOL = 1e-5


def build_model() -> tf.keras.Sequential:
    """Recreate the original CNN architecture and layer ordering."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(
                32,
                kernel_size=(3, 3),
                activation="relu",
                padding="valid",
                input_shape=(32, 32, 3),
            ),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(
                64,
                kernel_size=(3, 3),
                activation="relu",
                padding="valid",
            ),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(
                128,
                kernel_size=(3, 3),
                activation="relu",
                padding="valid",
            ),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(43, activation="softmax"),
        ]
    )


def load_weights() -> list[np.ndarray]:
    if not WEIGHTS_ARCHIVE.is_file():
        raise FileNotFoundError(f"Weights archive not found: {WEIGHTS_ARCHIVE}")

    try:
        with np.load(WEIGHTS_ARCHIVE, allow_pickle=False) as archive:
            if "num_weight_arrays" not in archive.files:
                raise ValueError("Weights archive is missing 'num_weight_arrays'.")
            count = int(np.asarray(archive["num_weight_arrays"]).item())
            if count != WEIGHT_ARRAY_COUNT:
                raise ValueError(
                    f"Expected {WEIGHT_ARRAY_COUNT} weight arrays, found {count}."
                )

            keys = [f"weight_{index}" for index in range(WEIGHT_ARRAY_COUNT)]
            missing = [key for key in keys if key not in archive.files]
            if missing:
                raise ValueError(f"Weights archive is missing arrays: {missing}.")
            return [np.array(archive[key]) for key in keys]
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read weights archive: {error}") from error


def load_reference_data() -> tuple[np.ndarray, np.ndarray]:
    if not REFERENCE_ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Reference predictions archive not found: {REFERENCE_ARCHIVE}"
        )

    try:
        with np.load(REFERENCE_ARCHIVE, allow_pickle=False) as archive:
            required_keys = {"inputs", "predictions"}
            missing = required_keys.difference(archive.files)
            if missing:
                raise ValueError(
                    f"Reference archive is missing arrays: {sorted(missing)}."
                )
            inputs = np.array(archive["inputs"])
            reference_predictions = np.array(archive["predictions"])
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read reference archive: {error}") from error

    if inputs.shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Expected reference inputs with shape {EXPECTED_INPUT_SHAPE}, "
            f"got {inputs.shape}."
        )
    if inputs.dtype != np.float32:
        raise ValueError(
            f"Expected float32 reference inputs, got {inputs.dtype}."
        )
    if reference_predictions.shape != EXPECTED_PREDICTION_SHAPE:
        raise ValueError(
            f"Expected reference predictions with shape "
            f"{EXPECTED_PREDICTION_SHAPE}, got {reference_predictions.shape}."
        )
    if not np.isfinite(inputs).all():
        raise ValueError("Reference inputs contain non-finite values.")
    if not np.isfinite(reference_predictions).all():
        raise ValueError("Reference predictions contain non-finite values.")

    return inputs, reference_predictions


def main() -> None:
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing validation report: {REPORT_PATH}"
        )

    inputs, reference_predictions = load_reference_data()
    model = build_model()
    if tuple(model.input_shape) != EXPECTED_MODEL_INPUT_SHAPE:
        raise ValueError(
            f"Unexpected model input shape {model.input_shape}; "
            f"expected {EXPECTED_MODEL_INPUT_SHAPE}."
        )
    if tuple(model.output_shape) != EXPECTED_MODEL_OUTPUT_SHAPE:
        raise ValueError(
            f"Unexpected model output shape {model.output_shape}; "
            f"expected {EXPECTED_MODEL_OUTPUT_SHAPE}."
        )
    if model.count_params() != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PARAMETER_COUNT} parameters, "
            f"got {model.count_params()}."
        )

    try:
        model.set_weights(load_weights())
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Could not apply exported weights to the reconstructed CNN: {error}"
        ) from error

    reconstructed_predictions = model.predict(inputs, verbose=0)
    if reconstructed_predictions.shape != EXPECTED_PREDICTION_SHAPE:
        raise ValueError(
            f"Expected reconstructed predictions with shape "
            f"{EXPECTED_PREDICTION_SHAPE}, got {reconstructed_predictions.shape}."
        )
    if not np.isfinite(reconstructed_predictions).all():
        raise ValueError("Reconstructed predictions contain non-finite values.")

    absolute_difference = np.abs(
        reference_predictions - reconstructed_predictions
    )
    top1_agreement = np.mean(
        np.argmax(reference_predictions, axis=1)
        == np.argmax(reconstructed_predictions, axis=1)
    )
    predictions_close = np.allclose(
        reference_predictions,
        reconstructed_predictions,
        rtol=ALLCLOSE_RTOL,
        atol=ALLCLOSE_ATOL,
    )
    report: dict[str, Any] = {
        "reference_archive": str(REFERENCE_ARCHIVE.relative_to(PROJECT_ROOT)),
        "weights_archive": str(WEIGHTS_ARCHIVE.relative_to(PROJECT_ROOT)),
        "samples": int(inputs.shape[0]),
        "input_shape": list(inputs.shape),
        "prediction_shape": list(reconstructed_predictions.shape),
        "maximum_absolute_difference": float(np.max(absolute_difference)),
        "mean_absolute_difference": float(np.mean(absolute_difference)),
        "top1_class_agreement_percent": float(top1_agreement * 100.0),
        "allclose": {
            "passed": bool(predictions_close),
            "rtol": ALLCLOSE_RTOL,
            "atol": ALLCLOSE_ATOL,
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with REPORT_PATH.open("x", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)
            report_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing validation report: {REPORT_PATH}"
        ) from error

    print(json.dumps(report, indent=2))
    print(f"Validation report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
