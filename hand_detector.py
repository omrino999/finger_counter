import urllib.request
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import hand_landmarker as hand_landmarker_module
from mediapipe.tasks.python.vision.core import image as mp_image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as vision_task_running_mode_module

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _ensure_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH
    print(f"Downloading hand landmarker model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


_KEY_LANDMARKS = (0, 4, 8, 12, 16, 20)   # wrist + all fingertips
_MIN_PRESENCE  = 0.5                       # hand-level presence threshold


def _presence(lm) -> float:
    """Return landmark presence score, defaulting to 1.0 when absent or None."""
    v = getattr(lm, "presence", None)
    return float(v) if v is not None else 1.0


def _hand_plausible(
    lm_norm,
    *,
    ignore_top_fraction: float | None,
    min_bbox_area_norm: float | None,
) -> bool:
    """Drop spurious detections (upper-frame clutter, low-confidence blobs).

    Checks:
      1. Mean y above ignore_top_fraction → reject (face / background noise).
      2. Bounding-box area too small → reject (distant / partial hand).
      3. Key landmarks (wrist + fingertips) have low presence scores → reject.
    """
    xs = [p.x for p in lm_norm]
    ys = [p.y for p in lm_norm]
    mean_y = sum(ys) / len(ys)
    if ignore_top_fraction is not None and mean_y < ignore_top_fraction:
        return False
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    area = w * h
    if min_bbox_area_norm is not None and area < min_bbox_area_norm:
        return False
    # Improvement 5: reject detections where key landmarks are low-confidence
    if any(_presence(lm_norm[i]) < _MIN_PRESENCE for i in _KEY_LANDMARKS):
        return False
    return True


class HandDetector:
    """MediaPipe Tasks Hand Landmarker (video mode) + optional drawing."""

    def __init__(
        self,
        max_hands: int = 1,
        min_detection_confidence: float = 0.65,
        min_hand_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
        ignore_top_fraction: float | None = 0.28,
        min_bbox_area_norm: float | None = 0.004,
    ):
        model_path = _ensure_model()
        base_options = base_options_module.BaseOptions(model_asset_path=str(model_path))
        options = hand_landmarker_module.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision_task_running_mode_module.VisionTaskRunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = hand_landmarker_module.HandLandmarker.create_from_options(options)
        self._frame_ms = 0
        self._ignore_top_fraction = ignore_top_fraction
        self._min_bbox_area_norm = min_bbox_area_norm

    def reset_video_clock(self) -> None:
        """No-op kept for API compatibility. VIDEO mode requires monotonically
        increasing timestamps across the whole session, so we never reset."""

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def find_hands(self, frame: np.ndarray, draw: bool = True, fps: float = 30.0):
        """
        Returns (frame, hands). Each hand is a dict with:
          norm_lm: list of 21 normalized landmarks (.x, .y, .z in [0,1] image space)
          label: 'Left' or 'Right' (camera-oriented)
          lmList: pixel coords [[x,y,z], ...] like cvzone (z scaled by width)

        fps: actual frame-rate of the source (improvement 1 – real timestamps).
             Defaults to 30 fps when unknown.
        """
        self._frame_ms += max(1, round(1000.0 / fps))
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp_image_module.Image(mp_image_module.ImageFormat.SRGB, rgb)
        result = self._landmarker.detect_for_video(mp_img, self._frame_ms)

        hands = []
        conns = hand_landmarker_module.HandLandmarksConnections.HAND_CONNECTIONS

        for idx, lm_norm in enumerate(result.hand_landmarks):
            if not _hand_plausible(
                lm_norm,
                ignore_top_fraction=self._ignore_top_fraction,
                min_bbox_area_norm=self._min_bbox_area_norm,
            ):
                continue

            cats = result.handedness[idx] if idx < len(result.handedness) else []
            label = cats[0].category_name if cats else "Right"

            lm_list = [[int(p.x * w), int(p.y * h), p.z * w] for p in lm_norm]

            xs = [p.x for p in lm_norm]
            ys = [p.y for p in lm_norm]
            pad = 0.02
            bbox = (
                int((min(xs) - pad) * w),
                int((min(ys) - pad) * h),
                int((max(xs) - min(xs) + 2 * pad) * w),
                int((max(ys) - min(ys) + 2 * pad) * h),
            )
            cx = bbox[0] + bbox[2] // 2
            cy = bbox[1] + bbox[3] // 2

            hand = {
                "norm_lm": lm_norm,
                "label": label,
                "lmList": lm_list,
                "bbox": bbox,
                "center": (cx, cy),
            }
            hands.append(hand)

            if draw:
                for connection in conns:
                    s, e = connection.start, connection.end
                    x1, y1 = int(lm_norm[s].x * w), int(lm_norm[s].y * h)
                    x2, y2 = int(lm_norm[e].x * w), int(lm_norm[e].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                for p in lm_norm:
                    cv2.circle(
                        frame,
                        (int(p.x * w), int(p.y * h)),
                        5,
                        (255, 0, 255),
                        cv2.FILLED,
                    )
                cv2.rectangle(
                    frame,
                    (bbox[0] - 10, bbox[1] - 10),
                    (bbox[0] + bbox[2] + 10, bbox[1] + bbox[3] + 10),
                    (255, 0, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    label,
                    (bbox[0] - 20, bbox[1] - 20),
                    cv2.FONT_HERSHEY_PLAIN,
                    2,
                    (255, 0, 255),
                    2,
                )

        return frame, hands
