"""Convert the pruned Keras model to a fully integer INT8 TFLite model."""

import json
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MODEL = PROJECT_ROOT / "models" / "pruned_baseline.h5"
DATASET_ARCHIVE = PROJECT_ROOT / "dataset" / "processed" / "gtsrb_train_val.npz"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "optimized_int8_pruned.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "pruned_int8_conversion.json"

INPUT_SHAPE = (1, 32, 32, 3)
OUTPUT_SHAPE = (1, 43)
REPRESENTATIVE_SAMPLE_COUNT = 300
RANDOM_SEED = 42


def verify_versions() -> None:
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {keras.__version__}")
    if tf.__version__ != "2.15.1":
        raise RuntimeError(
            f"TensorFlow 2.15.1 is required; found {tf.__version__}."
        )
    if not keras.__version__.startswith("2.15"):
        raise RuntimeError(f"Keras 2.15 is required; found {keras.__version__}.")


def verify_paths() -> None:
    for path in (SOURCE_MODEL, DATASET_ARCHIVE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    existing_outputs = [path for path in (OUTPUT_MODEL, REPORT_PATH) if path.exists()]
    if existing_outputs:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(f"Refusing to overwrite existing output file(s): {paths}")


def load_source_model() -> tf.keras.Model:
    try:
        model = tf.keras.models.load_model(SOURCE_MODEL, compile=False)
    except Exception as error:
        raise RuntimeError(
            f"Could not load pruned source model {SOURCE_MODEL}: {error}"
        ) from error

    if tuple(model.input_shape) != (None, 32, 32, 3):
        raise ValueError(f"Unexpected source model input shape: {model.input_shape}.")
    if tuple(model.output_shape) != (None, 43):
        raise ValueError(f"Unexpected source model output shape: {model.output_shape}.")
    return model


def load_training_images() -> np.ndarray:
    try:
        with np.load(DATASET_ARCHIVE, allow_pickle=False) as dataset:
            if "X_train" not in dataset.files:
                raise ValueError("Training dataset archive is missing the X_train array.")
            x_train = np.array(dataset["X_train"])
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not load X_train from {DATASET_ARCHIVE}: {error}"
        ) from error

    if x_train.ndim != 4 or x_train.shape[1:] != (32, 32, 3):
        raise ValueError(
            f"X_train must have shape (N, 32, 32, 3); got {x_train.shape}."
        )
    if x_train.shape[0] < REPRESENTATIVE_SAMPLE_COUNT:
        raise ValueError(
            f"X_train contains {x_train.shape[0]} samples; "
            f"{REPRESENTATIVE_SAMPLE_COUNT} are required."
        )
    if x_train.dtype != np.float32:
        raise ValueError(f"X_train must have dtype float32; got {x_train.dtype}.")
    if not np.isfinite(x_train).all():
        raise ValueError("X_train contains non-finite pixel values.")
    if np.any((x_train < 0.0) | (x_train > 1.0)):
        raise ValueError("X_train pixel values must be in the range [0, 1].")
    return x_train


def build_representative_dataset(x_train: np.ndarray) -> tuple[Any, int]:
    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = rng.choice(
        x_train.shape[0],
        size=REPRESENTATIVE_SAMPLE_COUNT,
        replace=False,
    )

    def representative_dataset():
        for sample_index in sample_indices:
            image = x_train[int(sample_index) : int(sample_index) + 1]
            yield [image]

    return representative_dataset, len(sample_indices)


def get_quantization_parameters(
    detail: dict[str, Any],
    tensor_name: str,
) -> dict[str, float | int]:
    parameters = detail["quantization_parameters"]
    scales = np.asarray(parameters["scales"], dtype=np.float64).reshape(-1)
    zero_points = np.asarray(parameters["zero_points"], dtype=np.int64).reshape(-1)
    if scales.size != 1 or zero_points.size != 1:
        raise ValueError(
            f"{tensor_name} must have one per-tensor scale and zero point; "
            f"got {scales.size} scales and {zero_points.size} zero points."
        )

    scale = float(scales[0])
    zero_point = int(zero_points[0])
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{tensor_name} has an invalid quantization scale: {scale}.")
    if not -128 <= zero_point <= 127:
        raise ValueError(
            f"{tensor_name} zero point {zero_point} is outside the int8 range."
        )
    return {"scale": scale, "zero_point": zero_point}


def validate_interpreter(interpreter: tf.lite.Interpreter) -> dict[str, Any]:
    try:
        interpreter.allocate_tensors()
    except Exception as error:
        raise RuntimeError(f"Could not allocate TFLite tensors: {error}") from error

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one TFLite input tensor and one output tensor.")

    input_detail = inputs[0]
    output_detail = outputs[0]
    input_shape = tuple(int(value) for value in input_detail["shape"])
    output_shape = tuple(int(value) for value in output_detail["shape"])
    if input_shape != INPUT_SHAPE:
        raise ValueError(
            f"TFLite input shape is {input_shape}; expected {INPUT_SHAPE}."
        )
    if output_shape != OUTPUT_SHAPE:
        raise ValueError(
            f"TFLite output shape is {output_shape}; expected {OUTPUT_SHAPE}."
        )
    if input_detail["dtype"] != np.int8:
        raise ValueError(
            f"TFLite input dtype is {input_detail['dtype']}; expected int8."
        )
    if output_detail["dtype"] != np.int8:
        raise ValueError(
            f"TFLite output dtype is {output_detail['dtype']}; expected int8."
        )

    input_quantization = get_quantization_parameters(input_detail, "Input")
    output_quantization = get_quantization_parameters(output_detail, "Output")

    tensor_details = {
        int(detail["index"]): detail
        for detail in interpreter.get_tensor_details()
    }
    operations = interpreter._get_ops_details()
    if not operations:
        raise ValueError("Converted TFLite model contains no operations.")

    operator_names: list[str] = []
    for operation_index, operation in enumerate(operations):
        operator_names.append(str(operation["op_name"]))
        tensor_indices = [
            int(index)
            for index in np.concatenate(
                (operation["inputs"], operation["outputs"])
            )
            if int(index) >= 0
        ]
        for tensor_index in tensor_indices:
            detail = tensor_details.get(tensor_index)
            if detail is None:
                raise ValueError(
                    f"Operation {operation_index} references unknown "
                    f"tensor index {tensor_index}."
                )
            dtype = np.dtype(detail["dtype"])
            if not (
                np.issubdtype(dtype, np.integer)
                or np.issubdtype(dtype, np.bool_)
            ):
                raise ValueError(
                    f"Operation {operation_index} ({operation['op_name']}) "
                    f"uses non-integer tensor {detail['name']} with dtype {dtype}."
                )

    interpreter.set_tensor(input_detail["index"], np.zeros(INPUT_SHAPE, dtype=np.int8))
    try:
        interpreter.invoke()
    except Exception as error:
        raise RuntimeError(f"Converted TFLite model inference failed: {error}") from error
    output = interpreter.get_tensor(output_detail["index"])
    if output.shape != OUTPUT_SHAPE or output.dtype != np.int8:
        raise ValueError(
            f"Unexpected dummy inference output: shape={output.shape}, "
            f"dtype={output.dtype}."
        )

    return {
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "input_tensor_type": np.dtype(input_detail["dtype"]).name,
        "output_tensor_type": np.dtype(output_detail["dtype"]).name,
        "input_quantization_parameters": input_quantization,
        "output_quantization_parameters": output_quantization,
        "operation_tensor_dtypes_verified": True,
        "operation_tensor_dtype_verification_scope": (
            "Input and output tensors associated with each operation were checked "
            "for integer or boolean dtypes; operator kernel implementations were "
            "not independently verified."
        ),
        "operation_count": len(operations),
        "operations": sorted(set(operator_names)),
        "dummy_inference_executed": True,
    }


def save_report(report: dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_created = False
    try:
        with REPORT_PATH.open("x", encoding="utf-8") as report_file:
            report_created = True
            json.dump(report, report_file, indent=2, allow_nan=False)
            report_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite conversion report: {REPORT_PATH}"
        ) from error
    except (OSError, TypeError, ValueError) as error:
        if report_created:
            try:
                REPORT_PATH.unlink(missing_ok=True)
            except OSError as cleanup_error:
                raise RuntimeError(
                    f"Could not save conversion report to {REPORT_PATH}: {error}. "
                    f"An incomplete report remains because cleanup failed: "
                    f"{cleanup_error}"
                ) from cleanup_error
        raise RuntimeError(
            f"Could not save conversion report to {REPORT_PATH}: {error}"
        ) from error


def main() -> None:
    verify_versions()
    verify_paths()

    model = load_source_model()
    x_train = load_training_images()
    representative_dataset, representative_size = build_representative_dataset(
        x_train
    )
    if representative_size != REPRESENTATIVE_SAMPLE_COUNT:
        raise RuntimeError(
            f"Expected {REPRESENTATIVE_SAMPLE_COUNT} representative images; "
            f"selected {representative_size}."
        )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print(
        f"Converting {SOURCE_MODEL.relative_to(PROJECT_ROOT)} "
        f"using {representative_size} representative training images..."
    )
    try:
        tflite_model = converter.convert()
    except Exception as error:
        raise RuntimeError(
            "Full INT8 PTQ conversion failed. The converter was restricted to "
            "TFLITE_BUILTINS_INT8 and no float-operation fallback was enabled."
        ) from error
    if not tflite_model:
        raise RuntimeError("TensorFlow Lite conversion returned an empty model.")

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model_written = False
    try:
        with OUTPUT_MODEL.open("xb") as model_file:
            model_written = True
            model_file.write(tflite_model)
        validation = validate_interpreter(
            tf.lite.Interpreter(model_path=str(OUTPUT_MODEL))
        )
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite converted model: {OUTPUT_MODEL}"
        ) from error
    except Exception as error:
        if model_written:
            OUTPUT_MODEL.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not save or verify converted model {OUTPUT_MODEL}: {error}"
        ) from error

    model_size_bytes = OUTPUT_MODEL.stat().st_size
    report = {
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "source_model": str(SOURCE_MODEL.relative_to(PROJECT_ROOT)),
        "output_model": str(OUTPUT_MODEL.relative_to(PROJECT_ROOT)),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": model_size_bytes / (1024 * 1024),
        "representative_image_count": representative_size,
        "representative_dataset_source": "X_train only",
        "representative_dataset_seed": RANDOM_SEED,
        "optimization": "tf.lite.Optimize.DEFAULT",
        "supported_ops": ["TFLITE_BUILTINS_INT8"],
        "inference_input_type": "int8",
        "inference_output_type": "int8",
        "conversion_completed_successfully": True,
        "interpreter_validation": "passed",
        **validation,
    }
    try:
        save_report(report)
    except (OSError, RuntimeError) as error:
        raise RuntimeError(
            f"The converted model was successfully created and validated at "
            f"{OUTPUT_MODEL}, but the conversion report was not saved to "
            f"{REPORT_PATH}: {error}"
        ) from error

    print("Full INT8 PTQ conversion completed and verified.")
    print(f"Model: {OUTPUT_MODEL}")
    print(f"Size: {model_size_bytes} bytes ({report['model_size_mb']:.6f} MB)")
    print(
        f"Input: type={validation['input_tensor_type']}, "
        f"quantization={validation['input_quantization_parameters']}"
    )
    print(
        f"Output: type={validation['output_tensor_type']}, "
        f"quantization={validation['output_quantization_parameters']}"
    )
    print(
        f"Checked integer/boolean tensor dtypes for "
        f"{validation['operation_count']} operations; "
        "operator kernels were not independently verified."
    )
    print(f"Conversion report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
