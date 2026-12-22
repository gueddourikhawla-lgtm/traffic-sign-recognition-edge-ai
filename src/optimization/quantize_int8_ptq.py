"""Convert the FP32 baseline to a fully integer INT8 TFLite model using PTQ."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MODEL = PROJECT_ROOT / "models" / "baseline_fp32.keras"
DATASET_ARCHIVE = PROJECT_ROOT / "dataset" / "processed" / "gtsrb_train_val.npz"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "optimized_int8_ptq.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "int8_ptq_conversion.json"

EXPECTED_TRAIN_SHAPE = (31367, 32, 32, 3)
EXPECTED_INPUT_SHAPE = (1, 32, 32, 3)
EXPECTED_OUTPUT_SHAPE = (1, 43)
REPRESENTATIVE_SAMPLE_COUNT = 300
RANDOM_SEED = 42


def verify_paths() -> None:
    for path in (SOURCE_MODEL, DATASET_ARCHIVE):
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
                raise ValueError("Training dataset archive is missing the X_train array.")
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


def build_representative_dataset(
    x_train: np.ndarray,
) -> tuple[Any, int]:
    if x_train.shape[0] < REPRESENTATIVE_SAMPLE_COUNT:
        raise ValueError(
            f"X_train contains {x_train.shape[0]} samples; "
            f"{REPRESENTATIVE_SAMPLE_COUNT} are required."
        )

    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = rng.choice(
        x_train.shape[0], size=REPRESENTATIVE_SAMPLE_COUNT, replace=False
    )

    def representative_dataset():
        # TFLite expects a list of input tensors; each sample is a batch of one.
        for sample_index in sample_indices:
            yield [x_train[int(sample_index) : int(sample_index) + 1]]

    return representative_dataset, len(sample_indices)


def load_source_model() -> tf.keras.Model:
    try:
        model = tf.keras.models.load_model(SOURCE_MODEL, compile=False)
    except Exception as error:
        raise RuntimeError(f"Could not load source model {SOURCE_MODEL}: {error}") from error

    if tuple(model.input_shape) != (None, 32, 32, 3):
        raise ValueError(
            f"Unexpected source model input shape: {model.input_shape}."
        )
    if tuple(model.output_shape) != (None, 43):
        raise ValueError(
            f"Unexpected source model output shape: {model.output_shape}."
        )
    return model


def get_quantization_parameters(
    detail: dict[str, Any], tensor_name: str
) -> dict[str, Any]:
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
    return {"scale": scale, "zero_point": zero_point}


def validate_interpreter(interpreter: tf.lite.Interpreter) -> dict[str, Any]:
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

    input_quantization = get_quantization_parameters(input_detail, "Input")
    output_quantization = get_quantization_parameters(output_detail, "Output")

    # Invoke once to verify that the converted interpreter can execute the model.
    interpreter.set_tensor(
        input_detail["index"], np.zeros(EXPECTED_INPUT_SHAPE, dtype=np.int8)
    )
    interpreter.invoke()
    output = interpreter.get_tensor(output_detail["index"])
    if output.shape != EXPECTED_OUTPUT_SHAPE:
        raise ValueError(
            f"Dummy inference output shape is {output.shape}; "
            f"expected {EXPECTED_OUTPUT_SHAPE}."
        )

    return {
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "input_quantization": input_quantization,
        "output_quantization": output_quantization,
    }


def save_report(report: dict[str, Any]) -> None:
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
    verify_paths()
    model = load_source_model()
    x_train = load_training_images()
    representative_dataset, representative_size = build_representative_dataset(
        x_train
    )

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
            "Full INT8 PTQ conversion failed. The converter was restricted to "
            "TFLITE_BUILTINS_INT8 and no float-operation fallback was enabled."
        ) from error

    try:
        in_memory_validation = validate_interpreter(
            tf.lite.Interpreter(model_content=tflite_model)
        )
    except Exception as error:
        raise RuntimeError(
            f"Converted model failed TFLite INT8 validation: {error}"
        ) from error

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model_written = False
    try:
        # Exclusive file creation ensures an existing model is never overwritten.
        with OUTPUT_MODEL.open("xb") as model_file:
            model_file.write(tflite_model)
        model_written = True
        disk_validation = validate_interpreter(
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
        "model_path": str(OUTPUT_MODEL.relative_to(PROJECT_ROOT)),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": model_size_bytes / (1024 * 1024),
        "input_shape": disk_validation["input_shape"],
        "output_shape": disk_validation["output_shape"],
        "input_dtype": disk_validation["input_dtype"],
        "output_dtype": disk_validation["output_dtype"],
        "input_quantization": disk_validation["input_quantization"],
        "output_quantization": disk_validation["output_quantization"],
        "representative_dataset_size": representative_size,
        "representative_dataset_source": "X_train only",
        "representative_dataset_seed": RANDOM_SEED,
        "full_int8_quantization": True,
        "optimization": "tf.lite.Optimize.DEFAULT",
        "supported_ops": ["TFLITE_BUILTINS_INT8"],
        "inference_input_type": "int8",
        "inference_output_type": "int8",
        "interpreter_validation": "passed",
        "dummy_inference_executed": True,
        "in_memory_validation": in_memory_validation,
    }
    save_report(report)

    print("Full INT8 PTQ conversion completed and verified.")
    print(f"Model: {OUTPUT_MODEL}")
    print(f"Size: {model_size_bytes} bytes ({report['model_size_mb']:.6f} MB)")
    print(
        "Input: "
        f"shape={disk_validation['input_shape']}, "
        f"dtype={disk_validation['input_dtype']}, "
        f"quantization={disk_validation['input_quantization']}"
    )
    print(
        "Output: "
        f"shape={disk_validation['output_shape']}, "
        f"dtype={disk_validation['output_dtype']}, "
        f"quantization={disk_validation['output_quantization']}"
    )
    print(f"Representative samples: {representative_size} from X_train")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()