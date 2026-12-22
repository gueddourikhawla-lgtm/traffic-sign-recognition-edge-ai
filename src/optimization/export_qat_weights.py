"""Export the baseline Keras model weights to a Keras-version-neutral NPZ file."""

from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MODEL = PROJECT_ROOT / "models" / "baseline_fp32.keras"
OUTPUT_FILE = PROJECT_ROOT / "models" / "baseline_qat_weights.npz"
EXPECTED_WEIGHT_ARRAYS = 10


def main() -> None:
    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(f"Baseline model not found: {SOURCE_MODEL}")
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing weights archive: {OUTPUT_FILE}"
        )

    try:
        model = tf.keras.models.load_model(SOURCE_MODEL, compile=False)
    except Exception as error:
        raise RuntimeError(f"Could not load baseline model {SOURCE_MODEL}: {error}") from error

    weights = model.get_weights()
    if len(weights) != EXPECTED_WEIGHT_ARRAYS:
        raise ValueError(
            f"Expected {EXPECTED_WEIGHT_ARRAYS} weight arrays, found {len(weights)}."
        )

    archive_data = {
        f"weight_{index}": weight for index, weight in enumerate(weights)
    }
    archive_data["num_weight_arrays"] = np.asarray(len(weights), dtype=np.int64)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive creation prevents replacing a file created after the pre-check.
        with OUTPUT_FILE.open("xb") as archive_file:
            np.savez_compressed(archive_file, **archive_data)
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing weights archive: {OUTPUT_FILE}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"Could not write weights archive {OUTPUT_FILE}: {error}") from error

    print(f"Exported {len(weights)} weight arrays to {OUTPUT_FILE}")
    for index, weight in enumerate(weights):
        print(f"weight_{index}: shape={weight.shape}")


if __name__ == "__main__":
    main()
