"""Fine-tune the reconstructed baseline CNN with magnitude-based pruning."""

import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    import keras
except ImportError as error:
    raise RuntimeError(
        "Pruning requires TensorFlow 2.15.1, Keras 2.15, and "
        "TensorFlow Model Optimization 0.8.1."
    ) from error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_ARCHIVE = PROJECT_ROOT / "models" / "baseline_qat_weights.npz"
DATASET_ARCHIVE = PROJECT_ROOT / "dataset" / "processed" / "gtsrb_train_val.npz"
MODEL_OUTPUT = PROJECT_ROOT / "models" / "pruned_baseline.h5"
HISTORY_OUTPUT = PROJECT_ROOT / "results" / "pruning_training_history.json"

SEED = 42
NUM_CLASSES = 43
EXPECTED_WEIGHT_ARRAYS = 10
EXPECTED_PARAMETER_COUNT = 361067
BATCH_SIZE = 64
MAX_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 2
INITIAL_SPARSITY = 0.0
FINAL_SPARSITY = 0.50
LEARNING_RATE = 0.0001


def verify_versions() -> None:
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {keras.__version__}")
    print(f"TFMOT version: {tfmot.__version__}")

    if tf.__version__ != "2.15.1":
        raise RuntimeError(
            f"TensorFlow 2.15.1 is required; found {tf.__version__}."
        )
    if not keras.__version__.startswith("2.15"):
        raise RuntimeError(f"Keras 2.15 is required; found {keras.__version__}.")
    if tfmot.__version__ != "0.8.1":
        raise RuntimeError(
            f"TensorFlow Model Optimization 0.8.1 is required; "
            f"found {tfmot.__version__}."
        )


def verify_required_files() -> None:
    for path in (WEIGHTS_ARCHIVE, DATASET_ARCHIVE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    existing_outputs = [
        path for path in (MODEL_OUTPUT, HISTORY_OUTPUT) if path.exists()
    ]
    if existing_outputs:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(f"Refusing to overwrite existing output file(s): {paths}")


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        with np.load(DATASET_ARCHIVE, allow_pickle=False) as dataset:
            required_keys = {"X_train", "y_train", "X_val", "y_val"}
            missing_keys = required_keys.difference(dataset.files)
            if missing_keys:
                raise ValueError(
                    f"Dataset archive is missing keys: {sorted(missing_keys)}."
                )
            x_train = np.array(dataset["X_train"])
            y_train = np.array(dataset["y_train"])
            x_val = np.array(dataset["X_val"])
            y_val = np.array(dataset["y_val"])
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not load dataset {DATASET_ARCHIVE}: {error}") from error

    for name, images, labels in (
        ("training", x_train, y_train),
        ("validation", x_val, y_val),
    ):
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError(
                f"{name} images must have shape (N, 32, 32, 3); "
                f"got {images.shape}."
            )
        if images.shape[0] == 0 or labels.shape != (images.shape[0],):
            raise ValueError(
                f"{name} images and labels have incompatible or empty shapes: "
                f"{images.shape} and {labels.shape}."
            )
        if images.dtype != np.float32:
            raise ValueError(
                f"{name} images must have dtype float32; got {images.dtype}."
            )
        if not np.isfinite(images).all():
            raise ValueError(f"{name} images contain non-finite pixel values.")
        if np.any((images < 0.0) | (images > 1.0)):
            raise ValueError(f"{name} pixel values must be in the range [0, 1].")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(
                f"{name} labels must contain integers; got {labels.dtype}."
            )
        if np.any((labels < 0) | (labels >= NUM_CLASSES)):
            raise ValueError(
                f"{name} labels must be in the range [0, {NUM_CLASSES - 1}]."
            )

    return x_train, y_train, x_val, y_val


def build_original_model() -> tf.keras.Sequential:
    """Recreate the original CNN architecture without loading the Keras 3 model."""
    model = tf.keras.Sequential(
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
            tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    if tuple(model.input_shape) != (None, 32, 32, 3):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}.")
    if tuple(model.output_shape) != (None, NUM_CLASSES):
        raise ValueError(f"Unexpected model output shape: {model.output_shape}.")
    if model.count_params() != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PARAMETER_COUNT} model parameters, "
            f"got {model.count_params()}."
        )
    return model


def load_pretrained_weights(model: tf.keras.Model) -> None:
    try:
        with np.load(WEIGHTS_ARCHIVE, allow_pickle=False) as archive:
            if "num_weight_arrays" not in archive.files:
                raise ValueError("Weights archive is missing 'num_weight_arrays'.")
            weight_count = int(np.asarray(archive["num_weight_arrays"]).item())
            if weight_count != EXPECTED_WEIGHT_ARRAYS:
                raise ValueError(
                    f"Expected {EXPECTED_WEIGHT_ARRAYS} weight arrays, "
                    f"found {weight_count}."
                )

            keys = [f"weight_{index}" for index in range(EXPECTED_WEIGHT_ARRAYS)]
            missing_keys = [key for key in keys if key not in archive.files]
            if missing_keys:
                raise ValueError(
                    f"Weights archive is missing required arrays: {missing_keys}."
                )
            weights = [np.array(archive[key]) for key in keys]
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not load pretrained weights from {WEIGHTS_ARCHIVE}: {error}"
        ) from error

    expected_shapes = [weight.shape for weight in model.get_weights()]
    for index, (weight, expected_shape) in enumerate(zip(weights, expected_shapes)):
        if weight.shape != expected_shape:
            raise ValueError(
                f"weight_{index} has shape {weight.shape}; "
                f"expected {expected_shape}."
            )
        if not np.issubdtype(weight.dtype, np.floating):
            raise ValueError(
                f"weight_{index} must be floating point; got {weight.dtype}."
            )
        if not np.isfinite(weight).all():
            raise ValueError(f"weight_{index} contains non-finite values.")

    try:
        model.set_weights(weights)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Could not assign pretrained model weights: {error}") from error


def calculate_kernel_sparsity(model: tf.keras.Model) -> dict[str, int | float]:
    """Measure exact zero weights across Conv2D and Dense kernels only."""
    total_kernel_weights = 0
    zero_kernel_weights = 0
    kernel_layer_types = (tf.keras.layers.Conv2D, tf.keras.layers.Dense)

    for layer in model.layers:
        if isinstance(layer, kernel_layer_types):
            if not layer.built:
                raise ValueError(f"Cannot measure unbuilt layer: {layer.name}.")
            kernel = np.asarray(layer.kernel.numpy())
            total_kernel_weights += int(kernel.size)
            zero_kernel_weights += int(np.count_nonzero(kernel == 0))

    if total_kernel_weights == 0:
        raise ValueError("Model has no Conv2D or Dense kernel weights to measure.")

    actual_sparsity = zero_kernel_weights / total_kernel_weights
    return {
        "actual_kernel_sparsity": actual_sparsity,
        "actual_kernel_sparsity_percentage": actual_sparsity * 100.0,
        "total_kernel_weights": total_kernel_weights,
        "zero_kernel_weights": zero_kernel_weights,
    }


def create_temporary_path(directory: Path, suffix: str) -> Path:
    descriptor, path = tempfile.mkstemp(
        prefix=".prune_baseline_",
        suffix=suffix,
        dir=directory,
    )
    os.close(descriptor)
    return Path(path)


def save_outputs(
    model: tf.keras.Model,
    history_data: dict[str, Any],
) -> None:
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary_model: Path | None = None
    temporary_history: Path | None = None
    try:
        temporary_model = create_temporary_path(MODEL_OUTPUT.parent, ".tmp.h5")
        temporary_history = create_temporary_path(HISTORY_OUTPUT.parent, ".tmp.json")

        try:
            model.save(temporary_model)
        except Exception as error:
            raise RuntimeError(
                f"Could not save pruned model to {MODEL_OUTPUT}: {error}"
            ) from error

        try:
            with temporary_history.open("w", encoding="utf-8") as history_file:
                json.dump(history_data, history_file, indent=2, allow_nan=False)
                history_file.write("\n")
        except (OSError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"Could not write training history for {HISTORY_OUTPUT}: {error}"
            ) from error

        try:
            os.link(temporary_model, MODEL_OUTPUT)
        except FileExistsError as error:
            raise FileExistsError(
                f"Refusing to overwrite existing model: {MODEL_OUTPUT}"
            ) from error
        try:
            os.link(temporary_history, HISTORY_OUTPUT)
        except FileExistsError as error:
            raise FileExistsError(
                f"Refusing to overwrite existing history: {HISTORY_OUTPUT}"
            ) from error
    finally:
        for temporary_path in (temporary_model, temporary_history):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def main() -> None:
    verify_versions()
    verify_required_files()

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    x_train, y_train, x_val, y_val = load_dataset()
    original_model = build_original_model()
    load_pretrained_weights(original_model)

    steps_per_epoch = math.ceil(x_train.shape[0] / BATCH_SIZE)
    earliest_stopping_epoch = min(MAX_EPOCHS, EARLY_STOPPING_PATIENCE + 1)
    end_step = max(1, steps_per_epoch * earliest_stopping_epoch - 1)
    pruning_schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=INITIAL_SPARSITY,
        final_sparsity=FINAL_SPARSITY,
        begin_step=0,
        end_step=end_step,
    )
    try:
        pruned_model = tfmot.sparsity.keras.prune_low_magnitude(
            original_model,
            pruning_schedule=pruning_schedule,
        )
    except Exception as error:
        raise RuntimeError(
            "TFMOT failed to apply magnitude-based pruning; "
            "no unpruned fallback was attempted."
        ) from error

    pruned_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tfmot.sparsity.keras.UpdatePruningStep(),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        ),
    ]
    try:
        training = pruned_model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=MAX_EPOCHS,
            callbacks=callbacks,
            shuffle=True,
            verbose=1,
        )
    except Exception as error:
        raise RuntimeError(f"Pruned-model fine-tuning failed: {error}") from error

    validation_losses = training.history.get("val_loss")
    if not validation_losses:
        raise RuntimeError("Training completed without validation-loss history.")
    if not np.isfinite(validation_losses).all():
        raise RuntimeError("Training produced non-finite validation loss values.")
    best_epoch = int(np.argmin(validation_losses)) + 1

    try:
        stripped_model = tfmot.sparsity.keras.strip_pruning(pruned_model)
    except Exception as error:
        raise RuntimeError(f"Could not remove pruning wrappers: {error}") from error
    sparsity_metrics = calculate_kernel_sparsity(stripped_model)

    history_data = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "epochs_completed": len(training.history["loss"]),
        "best_epoch": best_epoch,
        "history": {
            key: [float(value) for value in values]
            for key, values in training.history.items()
        },
        "pruning": {
            "method": "magnitude-based",
            "schedule": "polynomial_decay",
            "initial_sparsity": INITIAL_SPARSITY,
            "final_sparsity": FINAL_SPARSITY,
            "target_sparsity": FINAL_SPARSITY,
            "begin_step": 0,
            "end_step": end_step,
            "steps_per_epoch": steps_per_epoch,
            **sparsity_metrics,
            "learning_rate": LEARNING_RATE,
            "early_stopping_monitor": "val_loss",
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "restore_best_weights": True,
        },
        "weight_source": str(WEIGHTS_ARCHIVE.relative_to(PROJECT_ROOT)),
        "dataset_source": str(DATASET_ARCHIVE.relative_to(PROJECT_ROOT)),
    }
    save_outputs(stripped_model, history_data)

    print(f"Best epoch: {best_epoch}")
    print(
        "Actual kernel sparsity: "
        f"{sparsity_metrics['actual_kernel_sparsity_percentage']:.2f}%"
    )
    print(f"Pruned model saved to: {MODEL_OUTPUT}")
    print(f"Pruning history saved to: {HISTORY_OUTPUT}")


if __name__ == "__main__":
    main()
