import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class TFLiteExporter:
    """Converts a trained YOLO ONNX model to TFLite INT8 via TensorFlow.

    Workflow:
    1. YOLO PT  -> ONNX  (via ultralytics export)
    2. ONNX     -> TF SavedModel  (via onnx-tf)
    3. SavedModel -> TFLite FP32
    4. TFLite FP32 -> TFLite INT8 via post-training quantization with calibration data
    """

    def __init__(self, config: dict):
        self.config = config
        self.deploy_cfg = config.get("quantization", {})
        self.export_dir = Path(config["output"]["export_dir"])
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def export_yolo_to_tflite(
        self,
        yolo_weights: str,
        calibration_images_txt: str,
        output_size: int = 320,
    ) -> Path:
        """Export YOLOv8 to a quantized INT8 TFLite model.

        Args:
            yolo_weights: Path to best.pt YOLO checkpoint.
            calibration_images_txt: Path to text file listing calibration image paths.
            output_size: Input resolution for TFLite model.

        Returns:
            Path to the exported .tflite file.
        """
        from ultralytics import YOLO

        logger.info("Exporting YOLO to TFLite INT8: %s", yolo_weights)

        model = YOLO(yolo_weights)

        tflite_path = model.export(
            format="tflite",
            imgsz=output_size,
            int8=True,
            data=self.config["data"]["yolo_dataset_yaml"],
        )

        dest = self.export_dir / "model_int8.tflite"
        if Path(tflite_path).exists():
            import shutil
            shutil.copy2(tflite_path, dest)
            logger.info("INT8 TFLite model saved: %s (size: %.1f MB)", dest, dest.stat().st_size / 1e6)
        else:
            logger.warning("TFLite export path not found: %s", tflite_path)

        return dest

    def benchmark_tflite(self, tflite_path: str, num_frames: int = 200, input_size: int = 320) -> dict:
        """Benchmark inference speed of a TFLite model on random inputs.

        Returns dict with mean_ms, std_ms, fps_mean.
        """
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        input_shape = input_details[0]["shape"]
        input_dtype = input_details[0]["dtype"]

        latencies = []
        for _ in range(num_frames):
            dummy = np.random.randint(0, 255, input_shape, dtype=np.uint8).astype(input_dtype)
            interpreter.set_tensor(input_details[0]["index"], dummy)
            t0 = time.perf_counter()
            interpreter.invoke()
            latencies.append((time.perf_counter() - t0) * 1000)

        mean_ms = float(np.mean(latencies))
        std_ms = float(np.std(latencies))
        fps = 1000.0 / mean_ms

        logger.info(
            "TFLite benchmark: %.1f +/- %.1f ms/frame (%.1f FPS)", mean_ms, std_ms, fps
        )
        return {"mean_ms": mean_ms, "std_ms": std_ms, "fps_mean": fps}


class TFLiteInferenceRunner:
    """Runs inference using a TFLite INT8 model for desktop simulation and Pi deployment."""

    def __init__(self, tflite_path: str):
        import tensorflow as tf

        self._interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        self._input_size = self._input_details[0]["shape"][1]
        logger.info("TFLiteInferenceRunner loaded: %s", tflite_path)

    def infer(self, frame: np.ndarray) -> list[dict]:
        """Run TFLite inference on a BGR frame and return detections."""
        import cv2

        input_dtype = self._input_details[0]["dtype"]
        resized = cv2.resize(frame, (self._input_size, self._input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb.astype(input_dtype), axis=0)

        self._interpreter.set_tensor(self._input_details[0]["index"], tensor)
        self._interpreter.invoke()

        output = self._interpreter.get_tensor(self._output_details[0]["index"])
        return self._parse_output(output, frame.shape)

    def _parse_output(self, output: np.ndarray, original_shape: tuple) -> list[dict]:
        """Parse raw TFLite output tensors into detection dicts."""
        detections = []
        h, w = original_shape[:2]

        if output.ndim == 3:
            preds = output[0]
            for pred in preds.T:
                if len(pred) < 6:
                    continue
                x_c, y_c, bw, bh = pred[:4]
                scores = pred[4:]
                class_id = int(np.argmax(scores))
                conf = float(scores[class_id])
                if conf < 0.3:
                    continue
                x1 = int((x_c - bw / 2) * w)
                y1 = int((y_c - bh / 2) * h)
                x2 = int((x_c + bw / 2) * w)
                y2 = int((y_c + bh / 2) * h)
                detections.append(
                    {"bbox": (x1, y1, x2, y2), "conf": conf, "class_id": class_id}
                )
        return detections
