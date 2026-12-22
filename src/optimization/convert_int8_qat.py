"""Convert the fine-tuned QAT model to a fully integer INT8 TFLite model."""

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    import keras
except ImportError as error:
    raise RuntimeError(
        "Conversion requires TensorFlow 2.15.1, Keras 2.15, and "
        "TensorFlow Model Optimization 0.8.1."
    ) from error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_MODEL = PROJECT_ROOT / "models" / "qat_finetuned.h5"
DATASET_ARCHIVE = PROJECT_ROOT / "dataset" / "processed" / "gtsrb_train_val.npz"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "optimized_int8_qat.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "int8_qat_conversion.json"

EXPECTED_INPUT_SHAPE = (1, 32, 32, 3)
EXPECTED_OUTPUT_SHAPE = (1, 43)
EXPECTED_MODEL_INPUT_SHAPE = (None, 32, 32, 3)
EXPECTED_MODEL_OUTPUT_SHAPE = (None, 43)
EXPECTED_TRAIN_SHAPE = (31367, 32, 32, 3)
REPRESENTATIVE_SAMPLE_COUNT = 300
REPRESENTATIVE_SEED = 42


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


def verify_paths() -> None:
    for path in (INPUT_MODEL, DATASET_ARCHIVE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    existing_outputs = [path for path in (OUTPUT_MODEL, REPORT_PATH) if path.exists()]
    if existing_outputs:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(f"Refusing to overwrite existing output file(s): {paths}")


def load_training_images() -> np.ndarray:
    try:
        with np.load(DATASET_ARCHIVE, allow_pickle=False) as dataset:
            if "X_train" not in dataset.files:
                raise ValueError("Dataset archive is missing the X_train array.")
            x_train = np.array(dataset["X_train"])
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not load X_train from {DATASET_ARCHIVE}: {error}"
        ) from error

    if x_train.shape != EXPECTED_TRAIN_SHAPE:
        raise ValueError(
            f"X_train has shape {x_train.shape}; expected {EXPECTED_TRAIN_SHAPE}."
        )
    if x_train.dtype != np.float32:
        raise ValueError(f"X_train must have dtype float32; got {x_train.dtype}.")
    if not np.isfinite(x_train).all():
        raise ValueError("X_train contains non-finite pixel values.")
    if np.any((x_train < 0.0) | (x_train > 1.0)):
        raise ValueError("X_train pixel values must be in the range [0, 1].")
    return x_train


def make_representative_dataset(
    x_train: np.ndarray,
) -> tuple[Any, int]:
    if x_train.shape[0] < REPRESENTATIVE_SAMPLE_COUNT:
        raise ValueError(
            f"X_train has {x_train.shape[0]} samples; at least "
            f"{REPRESENTATIVE_SAMPLE_COUNT} are required."
        )

    rng = np.random.default_rng(REPRESENTATIVE_SEED)
    sample_indices = rng.choice(
        x_train.shape[0], size=REPRESENTATIVE_SAMPLE_COUNT, replace=False
    )

    def representative_dataset():
        for sample_index in sample_indices:
            image_batch = x_train[int(sample_index) : int(sample_index) + 1]
            if image_batch.shape != EXPECTED_INPUT_SHAPE:
                raise ValueError(
                    "Representative sample has unexpected shape "
                    f"{image_batch.shape}."
                )
            yield [image_batch]

    return representative_dataset, len(sample_indices)


def load_qat_model() -> tf.keras.Model:
    try:
        with tfmot.quantization.keras.quantize_scope():
            model = tf.keras.models.load_model(INPUT_MODEL, compile=False)
    except Exception as error:
        raise RuntimeError(f"Could not load QAT model {INPUT_MODEL}: {error}") from error

    if tuple(model.input_shape) != EXPECTED_MODEL_INPUT_SHAPE:
        raise ValueError(
            f"QAT model input shape is {model.input_shape}; "
            f"expected {EXPECTED_MODEL_INPUT_SHAPE}."
        )
    if tuple(model.output_shape) != EXPECTED_MODEL_OUTPUT_SHAPE:
        raise ValueError(
            f"QAT model output shape is {model.output_shape}; "
            f"expected {EXPECTED_MODEL_OUTPUT_SHAPE}."
        )
    return model


def quantization_parameters(detail: dict[str, Any], tensor_name: str) -> dict[str, Any]:
    parameters = detail["quantization_parameters"]
    scales = np.asarray(parameters["scales"], dtype=np.float64).reshape(-1)
    zero_points = np.asarray(parameters["zero_points"], dtype=np.int64).reshape(-1)
    if scales.size != 1 or zero_points.size != 1:
        raise ValueError(
            f"{tensor_name} must have per-tensor quantization parameters; "
            f"found {scales.size} scales and {zero_points.size} zero points."
        )
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError(f"{tensor_name} has invalid quantization scale(s): {scales}.")
    return {
        "scale": float(scales[0]),
        "zero_point": int(zero_points[0]),
    }


def validate_full_int8(interpreter: tf.lite.Interpreter) -> dict[str, Any]:
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one TFLite input tensor and one output tensor.")

    input_detail = inputs[0]
    output_detail = outputs[0]
    input_shape = tuple(int(value) for value in input_detail["shape"])
    output_shape = tuple(int(value) for value in output_detail["shape"])
    if input_shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"TFLite input shape is {input_shape}; expected {EXPECTED_INPUT_SHAPE}."
        )
    if output_shape != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"TFLite output shape is {output_shape}; expected {EXPECTED_OUTPUT_SHAPE}."
        )
    if input_detail["dtype"] != np.int8:
        raise ValueError(
            f"TFLite input dtype is {input_detail['dtype']}; expected int8."
        )
    if output_detail["dtype"] != np.int8:
        raise ValueError(
            f"TFLite output dtype is {output_detail['dtype']}; expected int8."
        )

    tensor_details = {
        int(detail["index"]): detail for detail in interpreter.get_tensor_details()
    }
    try:
        operators = interpreter._get_ops_details()
    except AttributeError as error:
        raise RuntimeError(
            "This TensorFlow Lite interpreter cannot expose operator tensor types; "
            "full INT8 execution cannot be verified."
        ) from error
    if not operators:
        raise ValueError("TFLite model contains no executable operators.")

    operator_names: list[str] = []
    operator_tensor_dtypes: set[str] = set()
    for operator in operators:
        operator_name = str(operator["op_name"])
        operator_names.append(operator_name)
        tensor_indices = list(operator["inputs"]) + list(operator["outputs"])
        for tensor_index in tensor_indices:
            index = int(tensor_index)
            if index < 0:
                continue
            detail = tensor_details.get(index)
            if detail is None:
                raise ValueError(
                    f"Could not inspect tensor {index} used by {operator_name}."
                )
            dtype = np.dtype(detail["dtype"])
            operator_tensor_dtypes.add(dtype.name)
            if np.issubdtype(dtype, np.floating):
                raise ValueError(
                    f"Operation {operator_name} uses floating-point tensor "
                    f"{detail['name']} ({dtype}); refusing a partially quantized model."
                )

    input_quantization = quantization_parameters(input_detail, "Input")
    output_quantization = quantization_parameters(output_detail, "Output")

    # Execute one quantized dummy input and verify the dequantized result is finite.
    dummy_input = np.zeros(EXPECTED_INPUT_SHAPE, dtype=np.int8)
    interpreter.set_tensor(input_detail["index"], dummy_input)
    interpreter.invoke()
    quantized_output = interpreter.get_tensor(output_detail["index"])
    dequantized_output = (
        quantized_output.astype(np.float32) - output_quantization["zero_point"]
    ) * output_quantization["scale"]
    if dequantized_output.shape != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Dummy inference output shape is {dequantized_output.shape}; "
            f"expected {EXPECTED_OUTPUT_SHAPE}."
        )
    if not np.isfinite(dequantized_output).all():
        raise ValueError("Dummy inference produced non-finite dequantized values.")

    return {
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "input_quantization": input_quantization,
        "output_quantization": output_quantization,
        "operator_count": len(operators),
        "operator_names": operator_names,
        "operator_tensor_dtypes": sorted(operator_tensor_dtypes),
    }


def write_report(report: dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with REPORT_PATH.open("x", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)
            report_file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite conversion report: {REPORT_PATH}"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Could not save conversion report to {REPORT_PATH}: {error}"
        ) from error


def main() -> None:
    verify_versions()
    verify_paths()

    model = load_qat_model()
    x_train = load_training_images()
    representative_dataset, representative_count = make_representative_dataset(x_train)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    try:
        tflite_model = converter.convert()
    except Exception as error:
        raise RuntimeError(
            "TFLite conversion to fully quantized INT8 failed. "
            "No float-operation fallback was enabled."
        ) from error

    # Check the converted model before writing it, then check the saved artifact too.
    try:
        in_memory_validation = validate_full_int8(
            tf.lite.Interpreter(model_content=tflite_model)
        )
    except Exception as error:
        raise RuntimeError(
            f"Converted model failed full-INT8 validation: {error}"
        ) from error

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model_written = False
    try:
        with OUTPUT_MODEL.open("xb") as model_file:
            model_file.write(tflite_model)
        model_written = True
        disk_validation = validate_full_int8(
            tf.lite.Interpreter(model_path=str(OUTPUT_MODEL))
        )
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite TFLite model: {OUTPUT_MODEL}"
        ) from error
    except Exception as error:
        if model_written:
            OUTPUT_MODEL.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not save or validate TFLite model {OUTPUT_MODEL}: {error}"
        ) from error

    model_size_bytes = OUTPUT_MODEL.stat().st_size
    report = {
        "model": str(OUTPUT_MODEL.relative_to(PROJECT_ROOT)),
        "source_model": str(INPUT_MODEL.relative_to(PROJECT_ROOT)),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "tfmot_version": tfmot.__version__,
        "model_size_bytes": model_size_bytes,
        "model_size_mb": model_size_bytes / (1024 * 1024),
        "input_dtype": disk_validation["input_dtype"],
        "output_dtype": disk_validation["output_dtype"],
        "input_quantization": disk_validation["input_quantization"],
        "output_quantization": disk_validation["output_quantization"],
        "representative_dataset": {
            "source": "X_train only",
            "sample_count": representative_count,
            "selection": "NumPy default_rng(seed=42), without replacement",
            "seed": REPRESENTATIVE_SEED,
        },
        "full_int8_validation": {
            "passed": True,
            "operator_count": disk_validation["operator_count"],
            "operator_names": disk_validation["operator_names"],
            "operator_tensor_dtypes": disk_validation["operator_tensor_dtypes"],
            "dummy_inference_executed": True,
            "dequantized_output_finite": True,
        },
        "in_memory_validation": {
            "operator_count": in_memory_validation["operator_count"],
            "input_dtype": in_memory_validation["input_dtype"],
            "output_dtype": in_memory_validation["output_dtype"],
        },
    }
    write_report(report)

    print("INT8 QAT TFLite conversion completed and validated.")
    print(f"Model: {OUTPUT_MODEL}")
    print(f"Size: {model_size_bytes} bytes ({report['model_size_mb']:.6f} MB)")
    print(
        "Input: "
        f"{disk_validation['input_dtype']}, "
        f"scale={disk_validation['input_quantization']['scale']}, "
        f"zero_point={disk_validation['input_quantization']['zero_point']}"
    )
    print(
        "Output: "
        f"{disk_validation['output_dtype']}, "
        f"scale={disk_validation['output_quantization']['scale']}, "
        f"zero_point={disk_validation['output_quantization']['zero_point']}"
    )
    print(f"Representative samples: {representative_count} from X_train only")
    print(f"INT8 operators verified: {disk_validation['operator_count']}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
