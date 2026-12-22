"""Fine-tune the baseline CNN with TensorFlow Model Optimization QAT."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    import keras
except ImportError as error:
    raise RuntimeError(
        "QAT training requires TensorFlow 2.15.1, Keras 2.15, and "
        "TensorFlow Model Optimization 0.8.1."
    ) from error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_ARCHIVE = PROJECT_ROOT / "models" / "baseline_qat_weights.npz"
DATASET_ARCHIVE = PROJECT_ROOT / "dataset" / "processed" / "gtsrb_train_val.npz"
MODEL_OUTPUT = PROJECT_ROOT / "models" / "qat_finetuned.h5"
HISTORY_OUTPUT = PROJECT_ROOT / "results" / "qat_training_history.json"

SEED = 42
NUM_CLASSES = 43
EXPECTED_WEIGHT_ARRAYS = 10
EXPECTED_PARAMETER_COUNT = 361067
EXPECTED_TRAIN_SHAPE = (31367, 32, 32, 3)
EXPECTED_TRAIN_LABEL_SHAPE = (31367,)
EXPECTED_VALIDATION_SHAPE = (7842, 32, 32, 3)
EXPECTED_VALIDATION_LABEL_SHAPE = (7842,)
BATCH_SIZE = 64
MAX_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3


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

    expected = (
        ("X_train", x_train, EXPECTED_TRAIN_SHAPE),
        ("y_train", y_train, EXPECTED_TRAIN_LABEL_SHAPE),
        ("X_val", x_val, EXPECTED_VALIDATION_SHAPE),
        ("y_val", y_val, EXPECTED_VALIDATION_LABEL_SHAPE),
    )
    for name, array, expected_shape in expected:
        if array.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {array.shape}; expected {expected_shape}."
            )

    for name, images in (("X_train", x_train), ("X_val", x_val)):
        if images.dtype != np.float32:
            raise ValueError(f"{name} must have dtype float32; got {images.dtype}.")
        if not np.isfinite(images).all():
            raise ValueError(f"{name} contains non-finite pixel values.")
        if np.any((images < 0.0) | (images > 1.0)):
            raise ValueError(f"{name} pixel values must be in the range [0, 1].")

    for name, labels in (("y_train", y_train), ("y_val", y_val)):
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{name} must contain integer labels; got {labels.dtype}.")
        if np.any((labels < 0) | (labels >= NUM_CLASSES)):
            raise ValueError(f"{name} labels must be in the range [0, 42].")

    return x_train, y_train, x_val, y_val


def build_original_model() -> tf.keras.Sequential:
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
        raise ValueError(f"Unexpected original model input shape: {model.input_shape}.")
    if tuple(model.output_shape) != (None, NUM_CLASSES):
        raise ValueError(f"Unexpected original model output shape: {model.output_shape}.")
    parameter_count = model.count_params()
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PARAMETER_COUNT} original parameters, "
            f"got {parameter_count}."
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
                    f"Weights archive is missing arrays: {missing_keys}."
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
            raise ValueError(f"weight_{index} must be floating point; got {weight.dtype}.")
        if not np.isfinite(weight).all():
            raise ValueError(f"weight_{index} contains non-finite values.")

    try:
        model.set_weights(weights)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Could not assign pretrained model weights: {error}") from error


def save_history(history: dict[str, Any], best_epoch: int, final_metrics: dict[str, Any]) -> None:
    history_data = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "epochs_completed": len(history["loss"]),
        "best_epoch": best_epoch,
        "history": {
            key: [float(value) for value in values]
            for key, values in history.items()
        },
        "final_restored_weights_metrics": final_metrics,
    }

    HISTORY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        with HISTORY_OUTPUT.open("x", encoding="utf-8") as history_file:
            json.dump(history_data, history_file, indent=2)
            history_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite training history: {HISTORY_OUTPUT}"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Could not save training history to {HISTORY_OUTPUT}: {error}"
        ) from error


def main() -> None:
    verify_versions()
    verify_required_files()

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    x_train, y_train, x_val, y_val = load_dataset()
    original_model = build_original_model()
    load_pretrained_weights(original_model)

    try:
        qat_model = tfmot.quantization.keras.quantize_model(original_model)
    except Exception as error:
        raise RuntimeError(
            "TFMOT failed to apply quantization-aware training. "
            "No ordinary-training fallback was attempted."
        ) from error

    qat_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )
    training = qat_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[early_stopping],
        shuffle=True,
        verbose=1,
    )

    validation_losses = training.history.get("val_loss")
    if not validation_losses:
        raise RuntimeError("Training completed without validation-loss history.")
    best_epoch = int(np.argmin(validation_losses)) + 1

    train_metrics_raw = qat_model.evaluate(
        x_train, y_train, batch_size=BATCH_SIZE, verbose=0, return_dict=True
    )
    validation_metrics_raw = qat_model.evaluate(
        x_val, y_val, batch_size=BATCH_SIZE, verbose=0, return_dict=True
    )
    final_metrics = {
        "train": {key: float(value) for key, value in train_metrics_raw.items()},
        "validation": {
            key: float(value) for key, value in validation_metrics_raw.items()
        },
    }

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite trained QAT model: {MODEL_OUTPUT}"
        )
    try:
        qat_model.save(MODEL_OUTPUT)
    except Exception as error:
        raise RuntimeError(f"Could not save QAT model to {MODEL_OUTPUT}: {error}") from error

    save_history(training.history, best_epoch, final_metrics)
    print(f"Best epoch: {best_epoch}")
    print(
        "Final restored-model training metrics: "
        f"loss={final_metrics['train']['loss']:.6f}, "
        f"accuracy={final_metrics['train']['accuracy']:.6f}"
    )
    print(
        "Final restored-model validation metrics: "
        f"loss={final_metrics['validation']['loss']:.6f}, "
        f"accuracy={final_metrics['validation']['accuracy']:.6f}"
    )
    print(f"QAT model saved to: {MODEL_OUTPUT}")
    print(f"Training history saved to: {HISTORY_OUTPUT}")


if __name__ == "__main__":
    main()
