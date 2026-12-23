"""Convert the FP32 Keras baseline to a dynamically quantized TFLite model."""

from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MODEL = PROJECT_ROOT / "models" / "baseline_fp32.keras"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "optimized_hybrid.tflite"
BYTES_PER_MB = 1024 * 1024


def main() -> None:
    # Ensure the destination directory exists before attempting conversion.
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(f"Baseline Keras model not found: {SOURCE_MODEL}")
    if OUTPUT_MODEL.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing TFLite model: {OUTPUT_MODEL}"
        )

    original_size = SOURCE_MODEL.stat().st_size

    try:
        model = tf.keras.models.load_model(SOURCE_MODEL, compile=False)

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        # Dynamic range quantization requires no representative dataset.
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        if not tflite_model:
            raise ValueError("TensorFlow Lite conversion returned an empty model.")

        # Allocate tensors to read model metadata; inference is not run here.
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Exclusive creation prevents accidentally replacing an existing artifact.
        with OUTPUT_MODEL.open("xb") as model_file:
            model_file.write(tflite_model)
    except Exception as error:
        raise RuntimeError(f"Hybrid TFLite conversion failed: {error}") from error

    optimized_size = OUTPUT_MODEL.stat().st_size
    original_mb = original_size / BYTES_PER_MB
    optimized_mb = optimized_size / BYTES_PER_MB
    compression_ratio = original_size / optimized_size
    size_reduction = (original_size - optimized_size) / original_size * 100

    print(f"Original Keras model size: {original_mb:.6f} MB")
    print(f"Optimized TFLite model size: {optimized_mb:.6f} MB")
    print(f"Compression ratio: {compression_ratio:.2f}:1")
    print(f"Size reduction: {size_reduction:.2f}%")

    for label, details in (
        ("Input", input_details),
        ("Output", output_details),
    ):
        for index, detail in enumerate(details):
            dtype = detail["dtype"].__name__
            shape = tuple(int(dimension) for dimension in detail["shape"])
            print(f"{label} tensor {index}: dtype={dtype}, shape={shape}")

    print(f"Successfully saved dynamically quantized model: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()
