"""Rebuild the baseline CNN and load weights compatible with TensorFlow 2.15."""

from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = PROJECT_ROOT / "models" / "baseline_qat_compatible.weights.h5"
OUTPUT_PATH = PROJECT_ROOT / "models" / "baseline_qat_compatible.h5"
EXPECTED_INPUT_SHAPE = (None, 32, 32, 3)
EXPECTED_OUTPUT_SHAPE = (None, 43)
EXPECTED_PARAMETER_COUNT = 361067


def build_model() -> tf.keras.Sequential:
    """Create the CNN with the original architecture and layer order."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(
                32,
                kernel_size=3,
                activation="relu",
                padding="valid",
                input_shape=(32, 32, 3),
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(
                64,
                kernel_size=3,
                activation="relu",
                padding="valid",
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(
                128,
                kernel_size=3,
                activation="relu",
                padding="valid",
            ),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(43, activation="softmax"),
        ]
    )


def main() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Required weights file not found: {WEIGHTS_PATH}")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite the existing model: {OUTPUT_PATH}"
        )

    model = build_model()
    if tuple(model.input_shape) != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}; "
            f"expected {EXPECTED_INPUT_SHAPE}."
        )
    if tuple(model.output_shape) != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}; "
            f"expected {EXPECTED_OUTPUT_SHAPE}."
        )
    if model.count_params() != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Unexpected parameter count: {model.count_params()}; "
            f"expected {EXPECTED_PARAMETER_COUNT}."
        )

    try:
        model.load_weights(WEIGHTS_PATH)
    except Exception as error:
        raise RuntimeError(
            f"Could not load compatible weights from {WEIGHTS_PATH}: {error}"
        ) from error

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        model.save(OUTPUT_PATH)
    except Exception as error:
        raise RuntimeError(f"Could not save rebuilt model to {OUTPUT_PATH}: {error}") from error

    print(f"Successfully rebuilt and saved the QAT-compatible model: {OUTPUT_PATH}")
    model.summary()


if __name__ == "__main__":
    main()
