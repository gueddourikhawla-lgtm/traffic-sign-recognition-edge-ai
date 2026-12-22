"""Save deterministic reference predictions from the original Keras model."""

from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_fp32.keras"
OUTPUT_PATH = PROJECT_ROOT / "results" / "baseline_reference_predictions.npz"
INPUT_SHAPE = (100, 32, 32, 3)
EXPECTED_PREDICTION_SHAPE = (100, 43)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Baseline model not found: {MODEL_PATH}")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing predictions: {OUTPUT_PATH}"
        )

    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as error:
        raise RuntimeError(f"Could not load baseline model {MODEL_PATH}: {error}") from error

    rng = np.random.default_rng(42)
    inputs = rng.random(INPUT_SHAPE, dtype=np.float32)
    predictions = model.predict(inputs, verbose=0)

    if predictions.shape != EXPECTED_PREDICTION_SHAPE:
        raise ValueError(
            f"Expected prediction shape {EXPECTED_PREDICTION_SHAPE}, "
            f"got {predictions.shape}."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive creation ensures an existing archive is never overwritten.
        with OUTPUT_PATH.open("xb") as output_file:
            np.savez_compressed(
                output_file,
                inputs=inputs,
                predictions=predictions,
            )
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing predictions: {OUTPUT_PATH}"
        ) from error
    except Exception as error:
        raise RuntimeError(
            f"Could not save reference predictions to {OUTPUT_PATH}: {error}"
        ) from error

    print(f"Saved reference inputs and predictions to {OUTPUT_PATH}")
    print(f"Inputs shape: {inputs.shape}; predictions shape: {predictions.shape}")


if __name__ == "__main__":
    main()
