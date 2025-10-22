"""
Advanced Fire and Smoke Detection with Secondary Classification

This script implements a real-time fire and smoke detection system using a public, pre-trained
YOLO model (YOLOv8 via the ultralytics package) and OpenCV for video handling and visualization.

Key features:
- Stage 1: Primary detection using a public YOLO model trained on fire/smoke.
- Stage 2: Secondary classification to reduce false positives and assess severity, using:
  - Color analysis (HSV fire hues for fire; low saturation/lightness for smoke)
  - Motion analysis via background subtraction to validate smoke-like/turbulent movement
  - Rule-based severity: CRITICAL, WARNING, STANDBY

Dependencies:
- Python 3.8+
- opencv-python
- numpy
- ultralytics (for YOLOv8)

Install dependencies (PowerShell):
  pip install --upgrade pip
  pip install ultralytics opencv-python numpy

Public, pre-trained model weights (examples):
- Roboflow Universe hosts multiple public fire/smoke YOLOv8 models, e.g.:
  - Search "Roboflow Universe Fire Smoke YOLOv8" and select a project that provides a public
    YOLOv8 .pt checkpoint. Download the .pt file and note its path.
  - Example projects often provide direct download links for YOLOv8 weights in their docs.

How to use with your chosen model:
1) Download a publicly available YOLOv8 fire/smoke .pt weights file from a project repository
   (for example, a Roboflow Universe project or a GitHub release page that provides trained
   weights). Save it locally, e.g., D:\\models\\fire_smoke_yolov8.pt
2) Update MODEL_WEIGHTS_PATH below to point to your .pt weights file.
3) Run this script with a video source (0 for default webcam, or a file path):
   python advanced_fire_detection.py --source 0 --conf-primary 0.8 --conf-alert 0.9

Notes:
- The model must include classes for fire and/or smoke. The script maps class names containing
  "fire" or "flame" to label "Fire", and names containing "smoke" to label "Smoke".
- The secondary checks are intentionally lightweight to maintain near real-time performance.
  You can tune thresholds below to fit your environment and hardware.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# Attempt to import ultralytics for YOLOv8
try:
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover - makes script robust if ultralytics not installed
    YOLO = None  # will be checked at runtime with a helpful error message


# ============================
# Configurable constants
# ============================

# Path to your downloaded public YOLOv8 weights (.pt) trained on fire/smoke.
# Example: r"D:\\models\\fire_smoke_yolov8.pt"
MODEL_WEIGHTS_PATH: str = r"d:\Eit cv\yolo_runs\fire_smoke_only_v3\weights\best.pt"

# Inference settings
DEFAULT_INPUT_SIZE: int = 640         # YOLOv8 default square size (640 is a good tradeoff)
DEFAULT_CONF_PRIMARY: float = 0.35     # Stage 1 acceptance threshold (LOWERED for better recall)
DEFAULT_CONF_ALERT: float = 0.70       # Alert threshold (must exceed and pass secondary checks)
DEFAULT_IOU: float = 0.45              # NMS IOU threshold
DEFAULT_DEVICE: str = "auto"          # "auto" | "cpu" | "cuda"

# Secondary classification thresholds
FIRE_HOT_HUE_RANGES: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
    # HSV ranges for red/orange/yellow typical of flames (RELAXED for better detection)
    ((0, 50, 60), (20, 255, 255)),     # red to orange (relaxed saturation/value)
    ((15, 50, 60), (40, 255, 255)),    # orange to yellow (wider range)
    ((165, 50, 60), (180, 255, 255)),  # wrap-around red (relaxed)
]
FIRE_COLOR_MIN_RATIO: float = 0.05     # min fraction of fire-like pixels (LOWERED from 0.10)

SMOKE_MAX_SAT: int = 60                # smoke tends to be low saturation
SMOKE_MIN_VAL: int = 90                # avoid very dark (shadows) and very bright highlights only
SMOKE_COLOR_MIN_RATIO: float = 0.10    # min fraction of smoke-like pixels inside box

MOTION_MIN_RATIO: float = 0.03         # min fraction of moving pixels inside box

# Severity thresholds
CRITICAL_AREA_RATIO: float = 0.20      # >20% frame coverage is CRITICAL
SMOKE_DENSE_MEAN_GRAY: int = 90        # lower mean gray implies darker/dense smoke (0-255)


@dataclass
class Detection:
    """Represents a single detection.

    Attributes:
        bbox: (x1, y1, x2, y2) pixel coordinates in the original frame.
        conf: Confidence score in [0, 1].
        label: Simplified label, one of {"Fire", "Smoke", <other/raw>}.
        cls_id: Original class id from the model, if available.
        crop: Cropped image patch as a numpy array (H, W, 3) in BGR.
        frame_area: Total frame area in pixels.
        box_area: Bounding box area in pixels.
    """

    bbox: Tuple[int, int, int, int]
    conf: float
    label: str
    cls_id: Optional[int]
    crop: np.ndarray
    frame_area: int
    box_area: int


@dataclass
class ClassifiedDetection(Detection):
    """Detection extended with secondary classification results."""

    confirmed: bool
    severity: str  # "CRITICAL" | "WARNING" | "STANDBY"
    reason: str


# Module-level background subtractor for motion analysis
_bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=True)


def load_model(model_path: str, config_path: Optional[str] = None, device: str = DEFAULT_DEVICE) -> Any:
    """Load a public pre-trained YOLO model and return the model handle.

    Inputs:
        model_path: Path to a YOLOv8 .pt weights file downloaded from a public repository.
        config_path: Unused for YOLOv8 .pt; provided for API compatibility if using other backends.
        device: "auto" (default), "cpu", or "cuda" to force device selection.

    Process:
        - Validates that the ultralytics package is available.
        - Loads the YOLOv8 model from the given weights.
        - Attempts to use GPU if available and device is "auto".

    Outputs:
        A YOLO model object from ultralytics, ready for inference.

    Raises:
        RuntimeError: If ultralytics is not installed or the weights path is invalid.
    """
    if YOLO is None:
        raise RuntimeError(
            "ultralytics is not installed. Install it with: pip install ultralytics"
        )

    model = YOLO(model_path)

    # Device selection is handled by ultralytics during predict; we keep the string to pass later
    model.overrides = model.overrides or {}
    if device in {"cpu", "cuda"}:
        model.overrides["device"] = device
    else:
        model.overrides["device"] = "auto"

    return model


def _map_label(raw_name: str) -> str:
    name = raw_name.lower()
    if any(k in name for k in ["fire", "flame", "blaze"]):
        return "Fire"
    if "smoke" in name:
        return "Smoke"
    return raw_name


def _clip_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    return max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)


def process_frame(
    frame: np.ndarray,
    net: Any,
    conf_primary: float = DEFAULT_CONF_PRIMARY,
    iou_threshold: float = DEFAULT_IOU,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> List[Detection]:
    """Run Stage 1 detection on a frame and return structured detections.

    Inputs:
        frame: BGR image (H, W, 3).
        net: YOLO model object from ultralytics.
        conf_primary: Minimum confidence to keep a detection for secondary classification (>= 0.80 suggested).
        iou_threshold: IOU threshold for NMS in the detector.
        input_size: Inference size for YOLO; larger sizes can improve recall, but reduce FPS.

    Process:
        - Runs YOLO inference.
        - Filters by confidence >= conf_primary.
        - Maps raw class names to {"Fire", "Smoke"} when possible.
        - Crops the image patch per detection to support secondary classification.
        - Computes box and frame areas for downstream severity rules.

    Outputs:
        List of Detection objects with bbox, conf, label, cls_id, crop, frame_area, and box_area.
    """
    h, w = frame.shape[:2]
    frame_area = int(h * w)

    # Run inference; stream=False returns a list; imgsz sets input scaling; conf is primary threshold
    # augment=True enables test-time augmentation for better detection at various scales/angles
    results = net.predict(
        source=frame,
        imgsz=input_size,
        conf=conf_primary,
        iou=iou_threshold,
        augment=True,  # Enable TTA for better recall
        verbose=False,
    )

    detections: List[Detection] = []
    if not results:
        return detections

    res = results[0]
    names = res.names if hasattr(res, "names") else getattr(net, "names", {})

    if res.boxes is None or len(res.boxes) == 0:
        return detections

    boxes = res.boxes
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, "xyxy") else None
    confs = boxes.conf.cpu().numpy() if hasattr(boxes, "conf") else None
    cls_ids = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes, "cls") else None

    if xyxy is None or confs is None or cls_ids is None:
        return detections

    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids):
        x1i, y1i, x2i, y2i = _clip_box(int(x1), int(y1), int(x2), int(y2), w, h)
        label_raw = names.get(int(cls_id), str(cls_id)) if isinstance(names, dict) else str(cls_id)
        label = _map_label(label_raw)
        
        # TEMPORARY: Skip smoke detections, only process fire
        if label == "Smoke":
            continue

        crop = frame[y1i:y2i, x1i:x2i].copy() if (y2i > y1i and x2i > x1i) else frame[0:1, 0:1].copy()
        box_area = int(max(0, (x2i - x1i)) * max(0, (y2i - y1i)))

        detections.append(
            Detection(
                bbox=(x1i, y1i, x2i, y2i),
                conf=float(conf),
                label=label,
                cls_id=int(cls_id),
                crop=crop,
                frame_area=frame_area,
                box_area=box_area,
            )
        )

    return detections


def _fire_color_ratio(bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    total = max(1, hsv.shape[0] * hsv.shape[1])
    mask_total = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in FIRE_HOT_HUE_RANGES:
        mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask_total = cv2.bitwise_or(mask_total, mask)
    ratio = float(np.count_nonzero(mask_total)) / float(total)
    return ratio


def _smoke_color_ratio_and_mean(bgr: np.ndarray) -> Tuple[float, float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Low saturation and not too dark -> likely smoke pixels
    smoke_mask = cv2.inRange(hsv, (0, 0, SMOKE_MIN_VAL), (180, SMOKE_MAX_SAT, 255))
    ratio = float(np.count_nonzero(smoke_mask)) / float(max(1, smoke_mask.size))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_gray = float(np.mean(gray))
    return ratio, mean_gray


def _motion_ratio_in_box(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    fg_mask = _bg_subtractor.apply(roi)
    # Treat shadows (127) as non-moving; focus on foreground (255)
    moving = np.count_nonzero(fg_mask == 255)
    total = max(1, roi.shape[0] * roi.shape[1])
    return float(moving) / float(total)


def apply_secondary_classification(
    detection_list: List[Detection],
    frame: Optional[np.ndarray] = None,
    conf_alert: float = DEFAULT_CONF_ALERT,
) -> List[ClassifiedDetection]:
    """Apply false-positive reduction and severity rules.

    Inputs:
        detection_list: Output from process_frame(). Each detection includes a crop and geometry.
        frame: Optional full frame (BGR). If provided, motion is measured in the original frame
               within each bounding box; otherwise motion is approximated using the crop only.
        conf_alert: Confidence threshold above which detections are eligible for CRITICAL/WARNING
                    if secondary checks pass. Below this but above primary threshold => STANDBY.

    Process:
        - For each detection:
          Fire:
            * Measure fraction of HSV pixels in warm hue ranges.
            * Confirm only if fire_color_ratio >= FIRE_COLOR_MIN_RATIO.
          Smoke:
            * Measure fraction of low-saturation, mid-value pixels and mean gray level.
            * Measure motion ratio inside the bounding box via background subtraction.
            * Confirm only if both color_ratio >= SMOKE_COLOR_MIN_RATIO and motion_ratio >= MOTION_MIN_RATIO.
          Other:
            * Mark as not confirmed.
        - Severity rules:
          * CRITICAL if confirmed and (box_area_ratio >= CRITICAL_AREA_RATIO or (Smoke and mean_gray <= SMOKE_DENSE_MEAN_GRAY)).
          * WARNING if confirmed but not CRITICAL and conf >= conf_alert.
          * STANDBY if not confirmed or conf in [primary, conf_alert).

    Outputs:
        List of ClassifiedDetection objects with confirmed flag, severity level, and reason text.
    """
    classified: List[ClassifiedDetection] = []
    for det in detection_list:
        x1, y1, x2, y2 = det.bbox
        # Motion analyzed on full frame if available; otherwise on crop (less accurate)
        motion_ratio = _motion_ratio_in_box(frame if frame is not None else det.crop, (x1, y1, x2, y2)) if frame is not None else _motion_ratio_in_box(det.crop, (0, 0, det.crop.shape[1], det.crop.shape[0]))

        box_area_ratio = (det.box_area / max(1.0, det.frame_area))
        confirmed = False
        severity = "STANDBY"
        reason_parts: List[str] = []

        if det.label == "Fire":
            fire_ratio = _fire_color_ratio(det.crop)
            reason_parts.append(f"fire_color_ratio={fire_ratio:.2f}")
            if fire_ratio >= FIRE_COLOR_MIN_RATIO:
                confirmed = True
            else:
                reason_parts.append("insufficient_fire_hues")

        elif det.label == "Smoke":
            smoke_ratio, mean_gray = _smoke_color_ratio_and_mean(det.crop)
            reason_parts.append(f"smoke_color_ratio={smoke_ratio:.2f}")
            reason_parts.append(f"motion_ratio={motion_ratio:.2f}")
            reason_parts.append(f"mean_gray={mean_gray:.0f}")
            if smoke_ratio >= SMOKE_COLOR_MIN_RATIO and motion_ratio >= MOTION_MIN_RATIO:
                confirmed = True
            else:
                if smoke_ratio < SMOKE_COLOR_MIN_RATIO:
                    reason_parts.append("insufficient_smoke_pixels")
                if motion_ratio < MOTION_MIN_RATIO:
                    reason_parts.append("insufficient_motion")

        else:
            reason_parts.append("unknown_label")

        # Determine severity
        if confirmed and det.conf >= conf_alert:
            if det.label == "Smoke":
                # Dense/dark smoke considered critical
                _, mean_gray = _smoke_color_ratio_and_mean(det.crop)
                if box_area_ratio >= CRITICAL_AREA_RATIO or mean_gray <= SMOKE_DENSE_MEAN_GRAY:
                    severity = "CRITICAL"
                else:
                    severity = "WARNING"
            elif det.label == "Fire":
                if box_area_ratio >= CRITICAL_AREA_RATIO:
                    severity = "CRITICAL"
                else:
                    severity = "WARNING"
            else:
                severity = "STANDBY"
        else:
            severity = "STANDBY"

        classified.append(
            ClassifiedDetection(
                bbox=det.bbox,
                conf=det.conf,
                label=det.label,
                cls_id=det.cls_id,
                crop=det.crop,
                frame_area=det.frame_area,
                box_area=det.box_area,
                confirmed=confirmed,
                severity=severity,
                reason=",".join(reason_parts),
            )
        )

    return classified


def _draw_overlay(frame: np.ndarray, det: ClassifiedDetection) -> None:
    x1, y1, x2, y2 = det.bbox
    color = (0, 165, 255) if det.label == "Fire" else ((200, 200, 200) if det.label == "Smoke" else (255, 255, 0))
    thickness = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    label = det.label
    conf_pct = int(round(det.conf * 100))
    text = f"{label} {conf_pct}% | {det.severity}"
    if det.severity == "STANDBY" and not det.confirmed:
        text += " (verifying)"

    # Text box
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    t_th = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, t_th)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 5), font, font_scale, (0, 0, 0), t_th, cv2.LINE_AA)


def main(video_source: Union[str, int] = 0,
         model_path: str = MODEL_WEIGHTS_PATH,
         conf_primary: float = DEFAULT_CONF_PRIMARY,
         conf_alert: float = DEFAULT_CONF_ALERT,
         iou_threshold: float = DEFAULT_IOU,
         input_size: int = DEFAULT_INPUT_SIZE,
         device: str = DEFAULT_DEVICE,
         frame_skip: int = 0) -> None:
    """Main loop: capture video, run detection, secondary classification, draw overlays.

    Inputs:
        video_source: Webcam index (e.g., 0) or path to a local video file.
        model_path: Path to the YOLOv8 weights (.pt) downloaded from a public source.
        conf_primary: Primary acceptance threshold (Stage 1). Suggested >= 0.80.
        conf_alert: Confirmation/alert threshold. Suggested >= 0.90.
        iou_threshold: IOU threshold for NMS.
        input_size: YOLO inference size. 640 is a good default; 512 can be faster, 768 can be more accurate.
        device: "auto" | "cpu" | "cuda".
        frame_skip: Number of frames to skip between inferences to improve FPS on weak hardware.

    Process:
        - Opens the video source.
        - Loads the YOLO model.
        - Processes each frame, optionally skipping frames for speed.
        - Applies secondary classification and draws overlays.
        - Prints console alerts for CRITICAL events.

    Outputs:
        None. Displays a window with annotated video. Press 'q' to quit.
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {video_source}")

    net = load_model(model_path=model_path, config_path=None, device=device)

    frame_idx = 0
    fps_smooth = None
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            run_inference = True
            if frame_skip > 0 and (frame_idx % (frame_skip + 1) != 0):
                run_inference = False

            detections: List[Detection] = []
            if run_inference:
                detections = process_frame(
                    frame=frame,
                    net=net,
                    conf_primary=conf_primary,
                    iou_threshold=iou_threshold,
                    input_size=input_size,
                )

            classified: List[ClassifiedDetection] = apply_secondary_classification(
                detections, frame=frame, conf_alert=conf_alert
            ) if detections else []

            # Draw overlays and emit alerts
            for cdet in classified:
                _draw_overlay(frame, cdet)
                if cdet.severity == "CRITICAL":
                    print(f"ALERT: CRITICAL {cdet.label} detected (conf={cdet.conf:.2f}, box={cdet.bbox})")

            # FPS display
            now = time.time()
            dt = now - last_time
            last_time = now
            fps = 1.0 / dt if dt > 0 else 0.0
            if fps_smooth is None:
                fps_smooth = fps
            else:
                fps_smooth = 0.9 * fps_smooth + 0.1 * fps

            cv2.putText(
                frame,
                f"FPS: {fps_smooth:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Fire/Smoke Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced Fire/Smoke Detection with Secondary Classification")
    parser.add_argument("--source", type=str, default="0", help="Video source: '0' for webcam, or path to video file")
    parser.add_argument("--weights", type=str, default=MODEL_WEIGHTS_PATH, help="Path to YOLOv8 .pt weights (public model)")
    parser.add_argument("--conf-primary", type=float, default=DEFAULT_CONF_PRIMARY, help="Primary detection threshold (Stage 1)")
    parser.add_argument("--conf-alert", type=float, default=DEFAULT_CONF_ALERT, help="Alert threshold for CRITICAL/WARNING")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="IOU threshold for NMS")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_INPUT_SIZE, help="YOLO inference size (e.g., 512, 640)")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--skip", type=int, default=0, help="Frames to skip between inferences (0 = none)")
    args = parser.parse_args()

    # Convert source to int if it's a digit (webcam index)
    if args.source.isdigit():
        args.source = int(args.source)
    return args


if __name__ == "__main__":
    ns = _parse_args()
    main(
        video_source=ns.source,
        model_path=ns.weights,
        conf_primary=ns["conf_primary"] if isinstance(ns, dict) else ns.conf_primary,
        conf_alert=ns["conf_alert"] if isinstance(ns, dict) else ns.conf_alert,
        iou_threshold=ns["iou"] if isinstance(ns, dict) else ns.iou,
        input_size=ns["imgsz"] if isinstance(ns, dict) else ns.imgsz,
        device=ns["device"] if isinstance(ns, dict) else ns.device,
        frame_skip=ns["skip"] if isinstance(ns, dict) else ns.skip,
    )
