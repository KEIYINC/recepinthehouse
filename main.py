from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent


def configure_matplotlib_cache() -> None:
    if "MPLCONFIGDIR" in os.environ:
        return
    for candidate in (
        BASE_DIR / ".cache" / "matplotlib",
        Path(tempfile.gettempdir()) / "recep-gesture-app-matplotlib",
    ):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError:
            continue
        os.environ["MPLCONFIGDIR"] = str(candidate)
        return


configure_matplotlib_cache()

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence


# Tunable gesture constants.
CAMERA_INDEX = 0
MIN_PYTHON = (3, 10)
WINDOW_NAME = "Recep Gesture App"
ASSETS_DIR = BASE_DIR / "assets"
MEDIA_MAP_PATH = BASE_DIR / "gesture_media_map.json"

STABLE_FRAME_TARGET = 7
COOLDOWN_SECONDS = 3.0
MEDIA_DISPLAY_SECONDS = 2.8

# Hand gesture thresholds. Values are relative to the detected hand size where noted.
OK_RING_MAX_SCALE_DISTANCE = 0.55
OK_EXTENDED_FINGERS_MIN = 2
COVER_CENTER_MAX_SCALE_DISTANCE = 1.45
COVER_EXTENDED_FINGERS_MIN = 2
FIST_EXTENDED_FINGERS_MAX = 1
FIST_TIP_TO_PALM_MAX_SCALE_DISTANCE = 1.45
FINGER_EXTENDED_MARGIN_SCALE = 0.13

INDEX_TIP_MAX_DISTANCE = 0.115
MAX_INDEX_TIP_Y_DIFF = 0.075
WRIST_ABOVE_SHOULDER_MARGIN = 0.015
HEAD_LEVEL_MARGIN = 0.13
FINGERTIP_ABOVE_WRIST_MARGIN = 0.02
MIN_WRIST_X_SPAN = 0.13

GESTURE_PRIORITY = [
    "ROOF_POSE",
    "COVER_POSE",
    "OK_SIGN",
    "SIDE_FIST",
]

DEFAULT_MEDIA_CANDIDATES = {
    "ROOF_POSE": [
        "Recep Kafam.jpg",
        "Recep Kafam.png",
        "recep_kafam.png",
    ],
    "OK_SIGN": [
        "Recep İvedik top.png",
        "Recep İvedik top.png",
        "recep ivedik top.png",
        "top.png",
    ],
    "COVER_POSE": [
        "recep ivedik kapak.png",
        "kapak.png",
    ],
    "SIDE_FIST": [
        "Recep ivedik eczane.png",
        "eczane.png",
    ],
}


@dataclass
class LoadedMedia:
    path: Path
    frames: list[np.ndarray]
    durations: list[float]

    def frame_at(self, elapsed_seconds: float) -> np.ndarray:
        if not self.frames:
            raise ValueError("Media has no frames.")
        if len(self.frames) == 1:
            return self.frames[0]

        total_duration = sum(self.durations) or 0.1
        t = elapsed_seconds % total_duration
        running = 0.0
        for frame, duration in zip(self.frames, self.durations):
            running += duration
            if t <= running:
                return frame
        return self.frames[-1]


@dataclass
class GestureCandidate:
    name: str
    candidate: bool
    reason: str
    metrics: dict[str, float | int | str | None]

    def metric_text(self) -> str:
        parts = []
        for key, value in self.metrics.items():
            if value is None:
                continue
            if isinstance(value, float):
                parts.append(f"{key}={value:.2f}")
            else:
                parts.append(f"{key}={value}")
        return ", ".join(parts)


def get_mediapipe_solutions():
    solutions = getattr(mp, "solutions", None)
    if solutions is None:
        version = getattr(mp, "__version__", "unknown")
        raise RuntimeError(
            "This app needs the classic MediaPipe Solutions API. "
            f"Installed mediapipe version is {version}. "
            "Run: python -m pip install 'mediapipe==0.10.14'"
        )
    return solutions


def landmark_xy(landmark) -> tuple[float, float]:
    return float(landmark.x), float(landmark.y)


def euclidean_xy(a, b) -> float:
    ax, ay = landmark_xy(a)
    bx, by = landmark_xy(b)
    return math.hypot(ax - bx, ay - by)


def distance_xy_points(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def visibility_ok(landmark, min_visibility: float = 0.45) -> bool:
    return getattr(landmark, "visibility", 1.0) >= min_visibility


def hand_scale(hand_landmarks) -> float:
    hand = hand_landmarks.landmark
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    palm_width = euclidean_xy(hand[hand_lm.INDEX_FINGER_MCP.value], hand[hand_lm.PINKY_MCP.value])
    palm_length = euclidean_xy(hand[hand_lm.WRIST.value], hand[hand_lm.MIDDLE_FINGER_MCP.value])
    return max(palm_width, palm_length, 0.001)


def hand_center(hand_landmarks) -> tuple[float, float]:
    hand = hand_landmarks.landmark
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    landmark_ids = [
        hand_lm.WRIST,
        hand_lm.INDEX_FINGER_MCP,
        hand_lm.MIDDLE_FINGER_MCP,
        hand_lm.RING_FINGER_MCP,
        hand_lm.PINKY_MCP,
    ]
    xs = [hand[lm.value].x for lm in landmark_ids]
    ys = [hand[lm.value].y for lm in landmark_ids]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def is_finger_extended(hand_landmarks, tip_id, pip_id) -> bool:
    hand = hand_landmarks.landmark
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    wrist = hand[hand_lm.WRIST.value]
    scale = hand_scale(hand_landmarks)
    tip_distance = euclidean_xy(hand[tip_id.value], wrist)
    pip_distance = euclidean_xy(hand[pip_id.value], wrist)
    return tip_distance > pip_distance + FINGER_EXTENDED_MARGIN_SCALE * scale


def extended_finger_count(hand_landmarks) -> int:
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    fingers = [
        (hand_lm.INDEX_FINGER_TIP, hand_lm.INDEX_FINGER_PIP),
        (hand_lm.MIDDLE_FINGER_TIP, hand_lm.MIDDLE_FINGER_PIP),
        (hand_lm.RING_FINGER_TIP, hand_lm.RING_FINGER_PIP),
        (hand_lm.PINKY_TIP, hand_lm.PINKY_PIP),
    ]
    return sum(1 for tip_id, pip_id in fingers if is_finger_extended(hand_landmarks, tip_id, pip_id))


def fingertip_palm_distances(hand_landmarks) -> list[float]:
    hand = hand_landmarks.landmark
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    center = hand_center(hand_landmarks)
    scale = hand_scale(hand_landmarks)
    tips = [
        hand_lm.INDEX_FINGER_TIP,
        hand_lm.MIDDLE_FINGER_TIP,
        hand_lm.RING_FINGER_TIP,
        hand_lm.PINKY_TIP,
    ]
    return [distance_xy_points(landmark_xy(hand[tip.value]), center) / scale for tip in tips]


def detect_ok_sign_for_hand(hand_landmarks, hand_name: str) -> GestureCandidate:
    if not hand_landmarks:
        return GestureCandidate("OK_SIGN", False, f"{hand_name} hand missing", {"hand": hand_name})

    hand = hand_landmarks.landmark
    hand_lm = get_mediapipe_solutions().hands.HandLandmark
    scale = hand_scale(hand_landmarks)
    thumb_index_distance = (
        euclidean_xy(hand[hand_lm.THUMB_TIP.value], hand[hand_lm.INDEX_FINGER_TIP.value]) / scale
    )
    extended_count = extended_finger_count(hand_landmarks)

    is_candidate = (
        thumb_index_distance <= OK_RING_MAX_SCALE_DISTANCE
        and extended_count >= OK_EXTENDED_FINGERS_MIN
    )
    reason = "thumb + index ring" if is_candidate else "need thumb-index ring"
    return GestureCandidate(
        "OK_SIGN",
        is_candidate,
        reason,
        {
            "hand": hand_name,
            "ring": thumb_index_distance,
            "open": extended_count,
        },
    )


def detect_ok_sign(left_hand_landmarks, right_hand_landmarks) -> GestureCandidate:
    candidates = [
        detect_ok_sign_for_hand(left_hand_landmarks, "left"),
        detect_ok_sign_for_hand(right_hand_landmarks, "right"),
    ]
    for candidate in candidates:
        if candidate.candidate:
            return candidate
    return min(candidates, key=lambda item: float(item.metrics.get("ring") or 999.0))


def detect_side_fist_for_hand(hand_landmarks, hand_name: str) -> GestureCandidate:
    if not hand_landmarks:
        return GestureCandidate("SIDE_FIST", False, f"{hand_name} hand missing", {"hand": hand_name})

    extended_count = extended_finger_count(hand_landmarks)
    palm_distances = fingertip_palm_distances(hand_landmarks)
    close_count = sum(1 for distance in palm_distances if distance <= FIST_TIP_TO_PALM_MAX_SCALE_DISTANCE)
    avg_tip_distance = sum(palm_distances) / len(palm_distances)
    is_candidate = (
        extended_count <= FIST_EXTENDED_FINGERS_MAX
        and close_count >= 3
    )
    reason = "side/closed fist" if is_candidate else "need closed fingers"
    return GestureCandidate(
        "SIDE_FIST",
        is_candidate,
        reason,
        {
            "hand": hand_name,
            "open": extended_count,
            "closed": close_count,
            "palm": avg_tip_distance,
        },
    )


def detect_side_fist(left_hand_landmarks, right_hand_landmarks) -> GestureCandidate:
    candidates = [
        detect_side_fist_for_hand(left_hand_landmarks, "left"),
        detect_side_fist_for_hand(right_hand_landmarks, "right"),
    ]
    for candidate in candidates:
        if candidate.candidate:
            return candidate
    return max(candidates, key=lambda item: int(item.metrics.get("closed") or 0))


def detect_cover_pose(left_hand_landmarks, right_hand_landmarks) -> GestureCandidate:
    if not left_hand_landmarks or not right_hand_landmarks:
        return GestureCandidate("COVER_POSE", False, "need both hands", {"center": None})

    left_scale = hand_scale(left_hand_landmarks)
    right_scale = hand_scale(right_hand_landmarks)
    avg_scale = max((left_scale + right_scale) / 2.0, 0.001)
    center_distance = distance_xy_points(hand_center(left_hand_landmarks), hand_center(right_hand_landmarks)) / avg_scale
    left_open = extended_finger_count(left_hand_landmarks)
    right_open = extended_finger_count(right_hand_landmarks)
    both_flat_enough = (
        left_open >= COVER_EXTENDED_FINGERS_MIN
        and right_open >= COVER_EXTENDED_FINGERS_MIN
    )
    is_candidate = (
        center_distance <= COVER_CENTER_MAX_SCALE_DISTANCE
        and both_flat_enough
    )
    reason = "stacked flat hands" if is_candidate else "need stacked flat hands"
    return GestureCandidate(
        "COVER_POSE",
        is_candidate,
        reason,
        {
            "center": center_distance,
            "left_open": left_open,
            "right_open": right_open,
        },
    )


def detect_roof_pose(pose_landmarks, left_hand_landmarks, right_hand_landmarks) -> tuple[bool, dict]:
    """Detects the inverted V / roof pose using normalized MediaPipe landmarks."""
    if not pose_landmarks or not left_hand_landmarks or not right_hand_landmarks:
        return False, {"reason": "need pose + both hands", "index_tip_distance": None}

    pose = pose_landmarks.landmark
    left_hand = left_hand_landmarks.landmark
    right_hand = right_hand_landmarks.landmark

    solutions = get_mediapipe_solutions()
    pose_lm = solutions.pose.PoseLandmark
    hand_lm = solutions.hands.HandLandmark

    required_pose = [
        pose_lm.NOSE,
        pose_lm.LEFT_SHOULDER,
        pose_lm.RIGHT_SHOULDER,
    ]
    if not all(visibility_ok(pose[lm.value]) for lm in required_pose):
        return False, {"reason": "pose landmarks low visibility", "index_tip_distance": None}

    nose = pose[pose_lm.NOSE.value]
    left_shoulder = pose[pose_lm.LEFT_SHOULDER.value]
    right_shoulder = pose[pose_lm.RIGHT_SHOULDER.value]

    left_wrist = left_hand[hand_lm.WRIST.value]
    right_wrist = right_hand[hand_lm.WRIST.value]
    left_index_tip = left_hand[hand_lm.INDEX_FINGER_TIP.value]
    right_index_tip = right_hand[hand_lm.INDEX_FINGER_TIP.value]

    shoulder_line_y = min(left_shoulder.y, right_shoulder.y)
    wrists_above_shoulders = (
        left_wrist.y < shoulder_line_y - WRIST_ABOVE_SHOULDER_MARGIN
        and right_wrist.y < shoulder_line_y - WRIST_ABOVE_SHOULDER_MARGIN
    )
    if not wrists_above_shoulders:
        return False, {"reason": "wrists below shoulders", "index_tip_distance": None}

    fingers_near_head = (
        left_index_tip.y <= nose.y + HEAD_LEVEL_MARGIN
        and right_index_tip.y <= nose.y + HEAD_LEVEL_MARGIN
    )
    if not fingers_near_head:
        return False, {"reason": "index tips below head level", "index_tip_distance": None}

    index_tip_distance = euclidean_xy(left_index_tip, right_index_tip)
    if index_tip_distance > INDEX_TIP_MAX_DISTANCE:
        return False, {
            "reason": "index tips too far",
            "index_tip_distance": index_tip_distance,
        }

    if abs(left_index_tip.y - right_index_tip.y) > MAX_INDEX_TIP_Y_DIFF:
        return False, {
            "reason": "index tips not level",
            "index_tip_distance": index_tip_distance,
        }

    fingertips_above_wrists = (
        left_index_tip.y < left_wrist.y - FINGERTIP_ABOVE_WRIST_MARGIN
        and right_index_tip.y < right_wrist.y - FINGERTIP_ABOVE_WRIST_MARGIN
    )
    if not fingertips_above_wrists:
        return False, {
            "reason": "fingertips not above wrists",
            "index_tip_distance": index_tip_distance,
        }

    wrist_span_x = abs(left_wrist.x - right_wrist.x)
    if wrist_span_x < MIN_WRIST_X_SPAN:
        return False, {
            "reason": "wrists too close",
            "index_tip_distance": index_tip_distance,
        }

    return True, {"reason": "roof shape", "index_tip_distance": index_tip_distance}


def detect_roof_candidate(pose_landmarks, left_hand_landmarks, right_hand_landmarks) -> GestureCandidate:
    candidate, detail = detect_roof_pose(pose_landmarks, left_hand_landmarks, right_hand_landmarks)
    return GestureCandidate(
        "ROOF_POSE",
        candidate,
        str(detail.get("reason", "-")),
        {"tip": detail.get("index_tip_distance")},
    )


def detect_frame_gestures(results) -> tuple[GestureCandidate | None, dict[str, GestureCandidate]]:
    candidates = {
        "ROOF_POSE": detect_roof_candidate(
            results.pose_landmarks,
            results.left_hand_landmarks,
            results.right_hand_landmarks,
        ),
        "COVER_POSE": detect_cover_pose(
            results.left_hand_landmarks,
            results.right_hand_landmarks,
        ),
        "OK_SIGN": detect_ok_sign(
            results.left_hand_landmarks,
            results.right_hand_landmarks,
        ),
        "SIDE_FIST": detect_side_fist(
            results.left_hand_landmarks,
            results.right_hand_landmarks,
        ),
    }
    for gesture_name in GESTURE_PRIORITY:
        candidate = candidates[gesture_name]
        if candidate.candidate:
            return candidate, candidates
    return None, candidates


def read_media_map() -> dict[str, list[str]]:
    if not MEDIA_MAP_PATH.exists():
        return DEFAULT_MEDIA_CANDIDATES

    try:
        with MEDIA_MAP_PATH.open("r", encoding="utf-8") as f:
            raw_map = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[warning] Could not read {MEDIA_MAP_PATH}: {exc}")
        return DEFAULT_MEDIA_CANDIDATES

    media_map: dict[str, list[str]] = {}
    for gesture_name, value in raw_map.items():
        if isinstance(value, str):
            media_map[gesture_name] = [value]
        elif isinstance(value, list):
            media_map[gesture_name] = [str(item) for item in value]
    return media_map or DEFAULT_MEDIA_CANDIDATES


def iter_asset_files() -> Iterable[Path]:
    if not ASSETS_DIR.exists():
        return []
    return (path for path in ASSETS_DIR.iterdir() if path.is_file())


def resolve_media_path(gesture_name: str, media_map: dict[str, list[str]]) -> tuple[Path | None, list[str]]:
    configured = media_map.get(gesture_name) or DEFAULT_MEDIA_CANDIDATES.get(gesture_name, [])
    expected = list(configured)
    assets_root = ASSETS_DIR.resolve()

    for name in configured:
        candidate = Path(name)
        if candidate.is_absolute():
            try:
                candidate.resolve().relative_to(assets_root)
            except ValueError:
                candidate = ASSETS_DIR / candidate.name
        elif candidate.parts and candidate.parts[0] == ASSETS_DIR.name:
            candidate = BASE_DIR / candidate
        else:
            candidate = ASSETS_DIR / candidate
        try:
            candidate.resolve().relative_to(assets_root)
        except ValueError:
            continue
        if candidate.exists() and candidate.is_file():
            return candidate, expected

    lookup = {path.name.casefold(): path for path in iter_asset_files()}
    for name in configured:
        found = lookup.get(Path(name).name.casefold())
        if found:
            return found, expected

    return None, expected


def load_gesture_media(media_map: dict[str, list[str]]) -> tuple[dict[str, LoadedMedia], dict[str, list[str]]]:
    media_by_gesture: dict[str, LoadedMedia] = {}
    expected_by_gesture: dict[str, list[str]] = {}

    for gesture_name in GESTURE_PRIORITY:
        media_path, expected = resolve_media_path(gesture_name, media_map)
        expected_by_gesture[gesture_name] = expected
        if media_path is None:
            print(f"[warning] No {gesture_name} media found. Expected one of: {', '.join(expected)}")
            continue

        media = load_media(media_path)
        if media is None:
            print(f"[warning] {gesture_name} media could not be loaded: {media_path}")
            continue

        media_by_gesture[gesture_name] = media
        print(f"[info] {gesture_name} media: {media_path}")

    return media_by_gesture, expected_by_gesture


def pil_image_to_bgra(image: Image.Image) -> np.ndarray:
    rgba = image.convert("RGBA")
    return cv2.cvtColor(np.array(rgba), cv2.COLOR_RGBA2BGRA)


def load_media(path: Path) -> LoadedMedia | None:
    suffix = path.suffix.casefold()
    try:
        if suffix == ".gif":
            with Image.open(path) as gif:
                frames = [pil_image_to_bgra(frame.copy()) for frame in ImageSequence.Iterator(gif)]
                durations = [
                    max(float(frame.info.get("duration", 100)) / 1000.0, 0.04)
                    for frame in ImageSequence.Iterator(gif)
                ]
            if not frames:
                print(f"[warning] GIF has no readable frames: {path}")
                return None
            return LoadedMedia(path=path, frames=frames, durations=durations or [0.1])

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"[warning] Could not load media file: {path}")
            return None
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        return LoadedMedia(path=path, frames=[image], durations=[MEDIA_DISPLAY_SECONDS])
    except OSError as exc:
        print(f"[warning] Could not load media file {path}: {exc}")
        return None


def resize_to_fit(image: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return image
    scale = min(max_width / width, max_height / height)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, new_size, interpolation=interpolation)


def overlay_media(frame: np.ndarray, media_frame: np.ndarray) -> np.ndarray:
    output = frame.copy()
    frame_h, frame_w = output.shape[:2]
    media = resize_to_fit(media_frame, int(frame_w * 0.86), int(frame_h * 0.78))
    media_h, media_w = media.shape[:2]

    x0 = (frame_w - media_w) // 2
    y0 = (frame_h - media_h) // 2
    x1 = x0 + media_w
    y1 = y0 + media_h

    roi = output[y0:y1, x0:x1]
    if media.shape[2] == 4:
        alpha = media[:, :, 3:4].astype(float) / 255.0
        media_bgr = media[:, :, :3]
        blended = (alpha * media_bgr + (1.0 - alpha) * roi).astype(np.uint8)
        output[y0:y1, x0:x1] = blended
    else:
        output[y0:y1, x0:x1] = media[:, :, :3]
    return output


def draw_text_panel(frame: np.ndarray, lines: list[str]) -> None:
    x, y = 12, 28
    line_height = 24
    panel_height = 18 + line_height * len(lines)
    panel_width = min(max(720, int(frame.shape[1] * 0.52)), frame.shape[1] - 6)
    overlay = frame.copy()
    cv2.rectangle(overlay, (6, 6), (panel_width, panel_height), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += line_height


def draw_landmarks(frame, results, mp_drawing, mp_holistic) -> None:
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)


def main() -> int:
    if sys.version_info < MIN_PYTHON:
        print("Python 3.10+ is recommended for this app.")

    try:
        mp_solutions = get_mediapipe_solutions()
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return 1

    media_map = read_media_map()
    media_by_gesture, expected_by_gesture = load_gesture_media(media_map)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open webcam. Check macOS camera permission and close other camera apps.")
        return 1

    mp_holistic = mp_solutions.holistic
    mp_drawing = mp_solutions.drawing_utils

    stable_frames = 0
    stable_gesture: str | None = None
    last_trigger_time = -COOLDOWN_SECONDS
    media_started_at: float | None = None
    active_gesture: str | None = None
    last_candidate: GestureCandidate | None = None
    last_candidates: dict[str, GestureCandidate] = {}
    fps = 0.0
    previous_time = time.perf_counter()

    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        ) as holistic:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("Could not read a frame from webcam. Trying again...")
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                rgb.flags.writeable = True

                now = time.perf_counter()
                elapsed = now - previous_time
                previous_time = now
                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    fps = instant_fps if fps == 0 else (fps * 0.88 + instant_fps * 0.12)

                detected_candidate, last_candidates = detect_frame_gestures(results)
                last_candidate = detected_candidate

                if detected_candidate is None:
                    stable_gesture = None
                    stable_frames = 0
                elif detected_candidate.name == stable_gesture:
                    stable_frames += 1
                else:
                    stable_gesture = detected_candidate.name
                    stable_frames = 1

                cooldown_remaining = max(0.0, COOLDOWN_SECONDS - (now - last_trigger_time))
                if detected_candidate and stable_frames >= STABLE_FRAME_TARGET and cooldown_remaining <= 0:
                    last_trigger_time = now
                    cooldown_remaining = COOLDOWN_SECONDS
                    active_gesture = detected_candidate.name
                    media_started_at = now
                    stable_frames = 0
                    stable_gesture = None

                draw_landmarks(frame, results, mp_drawing, mp_holistic)

                if media_started_at is not None and active_gesture is not None:
                    media_elapsed = now - media_started_at
                    if media_elapsed <= MEDIA_DISPLAY_SECONDS:
                        active_media = media_by_gesture.get(active_gesture)
                        if active_media:
                            frame = overlay_media(frame, active_media.frame_at(media_elapsed))
                        else:
                            cv2.putText(
                                frame,
                                f"{active_gesture} media missing",
                                (30, frame.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    else:
                        media_started_at = None
                        active_gesture = None

                candidate_name = last_candidate.name if last_candidate else "-"
                candidate_reason = last_candidate.reason if last_candidate else "no gesture"
                candidate_metrics = last_candidate.metric_text() if last_candidate else ""
                media_text = "-"
                if last_candidate and last_candidate.name in media_by_gesture:
                    media_text = media_by_gesture[last_candidate.name].path.name
                elif last_candidate:
                    media_text = "missing"

                gesture_summaries = []
                for gesture_name in GESTURE_PRIORITY:
                    gesture_candidate = last_candidates.get(gesture_name)
                    if not gesture_candidate:
                        continue
                    marker = "Y" if gesture_candidate.candidate else "n"
                    metrics = gesture_candidate.metric_text()
                    gesture_summaries.append(f"{gesture_name}:{marker} {metrics}".strip())

                lines = [
                    f"Gesture: {active_gesture or '-'}",
                    f"Candidate: {candidate_name} ({candidate_reason})",
                    f"stable frames: {stable_frames}/{STABLE_FRAME_TARGET}",
                    f"cooldown: {cooldown_remaining:.1f}s",
                    f"media: {media_text}",
                    f"debug: {candidate_metrics}",
                    f"FPS: {fps:.1f} | Q: quit",
                ]
                lines.extend(gesture_summaries[:4])
                draw_text_panel(frame, lines)

                if last_candidate and last_candidate.name not in media_by_gesture:
                    missing = ", ".join(expected_by_gesture.get(last_candidate.name, [])[:3])
                    cv2.putText(
                        frame,
                        f"Missing {last_candidate.name} media. Expected: {missing}",
                        (12, frame.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
