import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import yaml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Elder Watch inference on video or folder")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--deploy-config", default="configs/deploy.yaml")
    parser.add_argument(
        "--source",
        required=True,
        help="Path to a video file, a folder of videos, or '0' for webcam",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Path to YOLO .pt or .tflite weights",
    )
    parser.add_argument(
        "--classifier",
        default=None,
        help="Path to temporal_classifier.pkl",
    )
    parser.add_argument("--alerts-config", default="configs/alerts.yaml")
    parser.add_argument("--save-output", action="store_true", help="Save annotated output video")
    parser.add_argument("--no-display", action="store_true", help="Disable preview window")
    return parser.parse_args()


def get_video_sources(source: str) -> list[str]:
    if source == "0":
        return [0]
    path = Path(source)
    if path.is_file():
        return [str(path)]
    video_extensions = {".avi", ".mp4", ".mov", ".mkv"}
    return [str(p) for p in sorted(path.rglob("*")) if p.suffix.lower() in video_extensions]


def run_on_video(
    video_source,
    detector,
    extractor,
    classifier,
    flow_analyzer,
    engine,
    alert_manager,
    config: dict,
    deploy_cfg: dict,
    save_output: bool,
    show_display: bool,
) -> dict:
    from deploy.visualizer import draw_detections, draw_optical_flow_overlay
    from models.temporal_classifier import LABEL_NORMAL

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.warning("Cannot open: %s", video_source)
        return {}

    fps_target = deploy_cfg.get("runtime", {}).get("target_fps", 20)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_output and video_source != 0:
        out_path = Path("runs/deploy") / (Path(str(video_source)).stem + "_annotated.mp4")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_target, (w, h)
        )

    extractor.reset()
    classifier.reset()
    flow_analyzer.reset()
    engine.reset()

    frame_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()

        detections = detector.detect(frame)
        crops = detector.get_person_crops(frame, min_conf=0.5)
        bbox = crops[0][0]["bbox"] if crops else None
        features = extractor.extract(frame, bbox=bbox)
        flow_mag, _ = flow_analyzer.compute(frame)
        classifier.push(features.to_vector())
        temp_class, temp_conf = classifier.predict()
        decision = engine.decide(detections, features, flow_mag, temp_class, temp_conf)

        frame_times.append((time.perf_counter() - t0) * 1000)

        if decision.event in ("fall", "inactivity", "near_fall"):
            logger.info(
                "[%s] event=%s conf=%.2f rules=%s",
                time.strftime("%H:%M:%S"),
                decision.event,
                decision.confidence,
                decision.triggered_rules,
            )
            alert_manager.send(decision.event)

        landmarks = features.raw_landmarks if features.landmarks_visible else []
        annotated = draw_detections(frame, detections, decision, landmarks=landmarks)
        annotated = draw_optical_flow_overlay(annotated, flow_mag)

        if writer:
            writer.write(annotated)

        if show_display:
            cv2.imshow("Elder Watch", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()

    return {
        "mean_latency_ms": float(np.mean(frame_times)) if frame_times else 0.0,
        "fps": 1000.0 / (float(np.mean(frame_times)) + 1e-6) if frame_times else 0.0,
    }


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    with open(args.deploy_config) as f:
        deploy_cfg = yaml.safe_load(f)

    from models.yolo_detector import YOLODetector
    from models.pose_extractor import PoseFeatureExtractor
    from models.temporal_classifier import TemporalClassifier
    from models.optical_flow import OpticalFlowAnalyzer
    from models.decision_engine import FallDecisionEngine
    from alerts.alert_manager import AlertManager

    detector = YOLODetector(
        args.weights,
        conf_threshold=config["yolo"]["conf_threshold"],
        device=config["yolo"]["device"],
    )
    extractor = PoseFeatureExtractor(
        min_detection_confidence=config["pose"]["min_detection_confidence"],
    )
    classifier = TemporalClassifier(window_frames=config["temporal"]["window_frames"])
    clf_path = args.classifier or str(Path(config["output"]["train_dir"]) / "temporal_classifier.pkl")
    if Path(clf_path).exists():
        classifier.load(clf_path)

    flow_analyzer = OpticalFlowAnalyzer(
        motion_magnitude_threshold=config["decision"].get("optical_flow_threshold", 2.0)
    )
    engine = FallDecisionEngine(
        yolo_conf_threshold=config["decision"]["yolo_conf_threshold"],
        body_aspect_ratio_threshold=config["decision"]["body_aspect_ratio_threshold"],
        center_of_mass_threshold=config["decision"]["center_of_mass_threshold"],
        torso_vertical_angle_threshold=config["decision"]["torso_vertical_angle_threshold"],
        consecutive_frames_required=config["decision"]["consecutive_frames_required"],
        inactivity_seconds=config["decision"]["inactivity_seconds"],
    )
    alert_manager = AlertManager(
        config_path=args.alerts_config,
        cooldown_seconds=deploy_cfg.get("alert_cooldown_seconds", 30),
    )

    sources = get_video_sources(args.source)
    logger.info("Running inference on %d source(s)", len(sources))

    for source in sources:
        logger.info("Processing: %s", source)
        stats = run_on_video(
            video_source=source,
            detector=detector,
            extractor=extractor,
            classifier=classifier,
            flow_analyzer=flow_analyzer,
            engine=engine,
            alert_manager=alert_manager,
            config=config,
            deploy_cfg=deploy_cfg,
            save_output=args.save_output,
            show_display=not args.no_display,
        )
        if stats:
            logger.info(
                "Done: %.1f ms/frame  |  %.1f FPS", stats["mean_latency_ms"], stats["fps"]
            )

    extractor.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
