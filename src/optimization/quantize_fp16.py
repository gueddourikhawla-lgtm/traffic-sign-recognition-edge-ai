"""Convert the FP32 Keras baseline to a float16-weight TFLite model."""

from pathlib import Path

import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[2]
SOURCE_MODEL = BASE_DIR / "models" / "baseline_fp32.keras"
OUTPUT_MODEL = BASE_DIR / "models" / "optimized_fp16.tflite"
NUM_CLASSES = 43
IMAGE_SHAPE = (1, 32, 32, 3)


def validate_interpreter(interpreter: tf.lite.Interpreter) -> None:
    """Allocate and invoke a TFLite model once to validate its input/output."""
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected a single-input, single-output classification model.")

    input_detail = inputs[0]
    if tuple(input_detail["shape"]) != IMAGE_SHAPE:
        raise ValueError(
            f"Expected TFLite input shape {IMAGE_SHAPE}, "
            f"got {tuple(input_detail['shape'])}."
        )
    if input_detail["dtype"] != np.float32:
        raise ValueError(
            "Expected float32 TFLite input; "
            f"got {input_detail['dtype']}."
        )

    interpreter.set_tensor(input_detail["index"], np.zeros(IMAGE_SHAPE, dtype=np.float32))
    interpreter.invoke()
    output = interpreter.get_tensor(outputs[0]["index"])
    if output.shape != (1, NUM_CLASSES):
        raise ValueError(
            f"Expected {NUM_CLASSES} output classes, got shape {output.shape}."
        )


def main() -> None:
    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(f"Baseline model not found: {SOURCE_MODEL}")
    if OUTPUT_MODEL.exists():
        raise FileExistsError(
            f"Refusing to overwrite the existing TFLite model: {OUTPUT_MODEL}"
        )

    model = tf.keras.models.load_model(SOURCE_MODEL)
    if len(model.inputs) != 1 or tuple(model.input_shape[1:]) != (32, 32, 3):
        raise ValueError(
            "Expected one model input with shape (32, 32, 3); "
            f"got {model.input_shape}."
        )
    if len(model.outputs) != 1 or model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"Expected one output with {NUM_CLASSES} classes; got {model.output_shape}."
        )
    print(f"Loaded baseline model: {SOURCE_MODEL}")
    print(f"Model parameters: {model.count_params()}")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()

    # Validate the converted bytes before writing the final artifact.
    validate_interpreter(tf.lite.Interpreter(model_content=tflite_model))

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    try:
        with OUTPUT_MODEL.open("xb") as model_file:
            model_file.write(tflite_model)
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite the existing TFLite model: {OUTPUT_MODEL}"
        ) from error

    try:
        validate_interpreter(tf.lite.Interpreter(model_path=str(OUTPUT_MODEL)))
    except Exception:
        OUTPUT_MODEL.unlink(missing_ok=True)
        raise

    print(f"Saved and verified FP16-weight TFLite model: {OUTPUT_MODEL}")
    print(f"Model size: {OUTPUT_MODEL.stat().st_size / (1024 * 1024):.6f} MB")
    print(
        "Storage precision is float16 for eligible weights; runtime operation "
        "precision depends on the selected TFLite kernels and hardware."
    )


if __name__ == "__main__":
    main()
