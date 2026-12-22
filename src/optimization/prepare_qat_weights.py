"""Rebuild the CNN and restore its weights from the exported NPZ archive."""

from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_ARCHIVE = PROJECT_ROOT / "models" / "baseline_qat_weights.npz"
EXPECTED_WEIGHT_ARRAYS = 10
EXPECTED_INPUT_SHAPE = (None, 32, 32, 3)
EXPECTED_OUTPUT_SHAPE = (None, 43)
EXPECTED_PARAMETER_COUNT = 361067


def build_model() -> tf.keras.Sequential:
    """Build the original CNN architecture in its original layer order."""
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


def load_weights_from_archive() -> list[np.ndarray]:
    if not WEIGHTS_ARCHIVE.is_file():
        raise FileNotFoundError(f"Weights archive not found: {WEIGHTS_ARCHIVE}")

    try:
        with np.load(WEIGHTS_ARCHIVE, allow_pickle=False) as archive:
            if "num_weight_arrays" not in archive.files:
                raise ValueError("NPZ archive is missing 'num_weight_arrays'.")
            weight_count = int(np.asarray(archive["num_weight_arrays"]).item())
            if weight_count != EXPECTED_WEIGHT_ARRAYS:
                raise ValueError(
                    f"Expected {EXPECTED_WEIGHT_ARRAYS} weight arrays in the archive, "
                    f"found {weight_count}."
                )

            keys = [f"weight_{index}" for index in range(EXPECTED_WEIGHT_ARRAYS)]
            missing_keys = [key for key in keys if key not in archive.files]
            if missing_keys:
                raise ValueError(
                    f"Weights archive is missing required arrays: {missing_keys}"
                )
            return [np.array(archive[key]) for key in keys]
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read weights archive {WEIGHTS_ARCHIVE}: {error}") from error


def main() -> None:
    model = build_model()
    if tuple(model.input_shape) != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Unexpected input shape {model.input_shape}; "
            f"expected {EXPECTED_INPUT_SHAPE}."
        )
    if tuple(model.output_shape) != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Unexpected output shape {model.output_shape}; "
            f"expected {EXPECTED_OUTPUT_SHAPE}."
        )
    if model.count_params() != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Unexpected parameter count {model.count_params()}; "
            f"expected {EXPECTED_PARAMETER_COUNT}."
        )

    weights = load_weights_from_archive()
    try:
        model.set_weights(weights)
    except (ValueError, TypeError) as error:
        raise RuntimeError(
            f"NPZ weights do not match the CNN architecture: {error}"
        ) from error

    dummy_batch = np.zeros((1, 32, 32, 3), dtype=np.float32)
    predictions = model(dummy_batch, training=False).numpy()
    if predictions.shape != (1, 43):
        raise ValueError(
            f"Expected inference output shape (1, 43), got {predictions.shape}."
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Inference output contains non-finite values.")
    if not np.allclose(predictions.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Inference output probabilities do not sum to 1.")

    model.summary()
    print(
        "Successfully rebuilt the CNN, restored all 10 weight arrays, "
        "and verified inference."
    )


if __name__ == "__main__":
    main()
