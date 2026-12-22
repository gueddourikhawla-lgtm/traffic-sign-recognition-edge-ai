"""Convert the Keras FP32 baseline to an unquantized TensorFlow Lite model."""

from pathlib import Path

import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[2]
SOURCE_MODEL = BASE_DIR / "models" / "baseline_fp32.keras"
OUTPUT_MODEL = BASE_DIR / "models" / "baseline_fp32.tflite"
EXPECTED_INPUT_SHAPE = (1, 32, 32, 3)
EXPECTED_OUTPUT_SHAPE = (1, 43)


def validate_interpreter(interpreter: tf.lite.Interpreter) -> None:
    """Allocate and run the TFLite model, checking its classification signature."""
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected a model with exactly one input and one output.")

    input_detail = inputs[0]
    output_detail = outputs[0]
    input_shape = tuple(int(dimension) for dimension in input_detail["shape"])
    output_shape = tuple(int(dimension) for dimension in output_detail["shape"])

    if input_shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Expected input shape {EXPECTED_INPUT_SHAPE}, got {input_shape}."
        )
    if output_shape != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Expected output shape {EXPECTED_OUTPUT_SHAPE}, got {output_shape}."
        )
    if input_detail["dtype"] != np.float32:
        raise ValueError(
            f"Expected FP32 model input, got {input_detail['dtype']}."
        )
    if output_detail["dtype"] != np.float32:
        raise ValueError(
            f"Expected FP32 model output, got {output_detail['dtype']}."
        )

    # Invocation checks that the allocated model is executable, not just parseable.
    interpreter.set_tensor(
        input_detail["index"],
        np.zeros(EXPECTED_INPUT_SHAPE, dtype=np.float32),
    )
    interpreter.invoke()
    result = interpreter.get_tensor(output_detail["index"])
    if result.shape != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Expected inference output shape {EXPECTED_OUTPUT_SHAPE}, "
            f"got {result.shape}."
        )


def main() -> None:
    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(f"Baseline Keras model not found: {SOURCE_MODEL}")
    if OUTPUT_MODEL.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_MODEL}"
        )

    model = tf.keras.models.load_model(SOURCE_MODEL)
    if len(model.inputs) != 1 or tuple(model.input_shape) != (
        None,
        32,
        32,
        3,
    ):
        raise ValueError(
            "Expected Keras input shape (None, 32, 32, 3), "
            f"got {model.input_shape}."
        )
    if len(model.outputs) != 1 or tuple(model.output_shape) != (None, 43):
        raise ValueError(
            "Expected Keras output shape (None, 43), "
            f"got {model.output_shape}."
        )

    # No optimization or quantization options are applied: converter defaults
    # preserve the model's floating-point weights and operations.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Validate the in-memory conversion before creating the output file.
    validate_interpreter(tf.lite.Interpreter(model_content=tflite_model))

    try:
        # Exclusive creation prevents a race from overwriting a newly-created file.
        with OUTPUT_MODEL.open("xb") as model_file:
            model_file.write(tflite_model)
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_MODEL}"
        ) from error

    # Validate that the saved artifact is readable from its final path.
    validate_interpreter(tf.lite.Interpreter(model_path=str(OUTPUT_MODEL)))
    size_mb = OUTPUT_MODEL.stat().st_size / (1024 * 1024)
    print(f"Converted and verified TFLite model: {OUTPUT_MODEL}")
    print(f"Model size: {size_mb:.6f} MB")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError):
        raise
    except Exception as error:
        raise RuntimeError(f"FP32 TFLite conversion failed: {error}") from error