"""Single-object isolation, vector kinematics, and occlusion Re-ID."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.tracker import Track

CARDINAL_DIRECTIONS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")


def angle_to_cardinal(angle_deg: float) -> str:
    """Map an angle in [0, 360) degrees (0=East, 90=North) to a cardinal heading."""
    idx = int(((angle_deg + 22.5) % 360.0) // 45.0)
    return CARDINAL_DIRECTIONS[idx]


def compute_appearance_vector(
    frame: Optional[np.ndarray],
    bbox: Tuple[float, float, float, float],
    frame_shape: Tuple[int, int],
) -> np.ndarray:
    """Build an L2-normalized geometric + color-histogram identity vector."""
    h_img, w_img = frame_shape
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    geom = np.array([bw / max(1, w_img), bh / max(1, h_img), min(bw / bh, 4.0) / 4.0], dtype=np.float32)

    if frame is None:
        hist = np.zeros(16, dtype=np.float32)
    else:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w_img, int(x2)), min(h_img, int(y2))
        crop = frame[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            hist = np.zeros(16, dtype=np.float32)
        else:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            raw_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten().astype(np.float32)
            hist_sum = float(raw_hist.sum())
            hist = raw_hist / hist_sum if hist_sum > 0 else raw_hist

    vec = np.concatenate([geom, hist])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    return float(np.dot(vec_a, vec_b) / denom) if denom > 0 else 0.0


@dataclass(frozen=True)
class TargetState:
    """Per-frame kinematic and vector state of the selected object."""

    frame_idx: int
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    cx: float
    cy: float
    dx: float
    dy: float
    step_distance: float
    angle_deg: float
    cardinal_dir: str
    speed_px_s: float
    velocity_vec: Tuple[float, float]
    unit_heading: Tuple[float, float]
    accel_vec: Tuple[float, float]
    reacquired: bool = False


class TargetKinematics:
    """Isolates a single target ID and tracks its displacement, direction, speed, and trajectory."""

    def __init__(
        self,
        target_id: int,
        fps: float,
        ema_alpha: float = 0.30,
        min_move_px: float = 1.5,
        max_lost_frames: int = 30,
        reid_similarity_threshold: float = 0.65,
        reid_search_radius_px: float = 120.0,
    ) -> None:
        self.active_id = target_id
        self.fps = fps if fps > 0 else 30.0
        self.ema_alpha = ema_alpha
        self.min_move_px = min_move_px
        self.max_lost_frames = max_lost_frames
        self.reid_similarity_threshold = reid_similarity_threshold
        self.reid_search_radius_px = reid_search_radius_px

        self.lost_frames = 0
        self.history: List[TargetState] = []
        self.trajectory: List[Tuple[float, float]] = []

        self._prev_cx: Optional[float] = None
        self._prev_cy: Optional[float] = None
        self._prev_vel: Tuple[float, float] = (0.0, 0.0)
        self._ema_speed: Optional[float] = None
        self._last_angle: float = 0.0
        self._last_cardinal: str = "Stationary"
        self._target_vector: Optional[np.ndarray] = None

    def update(
        self,
        frame_idx: int,
        tracks: List[Track],
        frame: Optional[np.ndarray] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Optional[TargetState]:
        """Update kinematics for the selected object in the current frame."""
        if frame_shape is None and frame is not None:
            frame_shape = (frame.shape[0], frame.shape[1])

        by_id: Dict[int, Track] = {t.track_id: t for t in tracks}
        matched = by_id.get(self.active_id)
        reacquired = False

        if matched is None and self._target_vector is not None and frame_shape is not None and tracks:
            matched = self._attempt_vector_reid(tracks, frame, frame_shape)
            if matched is not None:
                self.active_id = matched.track_id
                reacquired = True

        if matched is None:
            self.lost_frames += 1
            return None

        self.lost_frames = 0
        x1, y1, x2, y2 = matched.bbox
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        if frame_shape is not None:
            feat = compute_appearance_vector(frame, matched.bbox, frame_shape)
            if self._target_vector is None:
                self._target_vector = feat
            else:
                blended = 0.85 * self._target_vector + 0.15 * feat
                norm = float(np.linalg.norm(blended))
                self._target_vector = blended / norm if norm > 0 else blended

        if self._prev_cx is None or self._prev_cy is None:
            dx, dy = 0.0, 0.0
        else:
            dx = cx - self._prev_cx
            dy = cy - self._prev_cy

        step_dist = math.hypot(dx, dy)
        vx = dx * self.fps
        vy = dy * self.fps
        ax = vx - self._prev_vel[0]
        ay = vy - self._prev_vel[1]

        if step_dist >= self.min_move_px:
            angle_deg = (math.degrees(math.atan2(-dy, dx)) + 360.0) % 360.0
            cardinal = angle_to_cardinal(angle_deg)
            unit_heading = (dx / step_dist, dy / step_dist)
            self._last_angle = angle_deg
            self._last_cardinal = cardinal
        else:
            angle_deg = self._last_angle
            cardinal = "Stationary"
            unit_heading = (0.0, 0.0)

        inst_speed = step_dist * self.fps
        if self._ema_speed is None:
            self._ema_speed = inst_speed
        else:
            self._ema_speed = self.ema_alpha * inst_speed + (1.0 - self.ema_alpha) * self._ema_speed

        state = TargetState(
            frame_idx=frame_idx,
            track_id=matched.track_id,
            class_name=matched.class_name,
            bbox=matched.bbox,
            cx=cx,
            cy=cy,
            dx=dx,
            dy=dy,
            step_distance=step_dist,
            angle_deg=angle_deg,
            cardinal_dir=cardinal,
            speed_px_s=self._ema_speed,
            velocity_vec=(vx, vy),
            unit_heading=unit_heading,
            accel_vec=(ax, ay),
            reacquired=reacquired,
        )

        self._prev_cx = cx
        self._prev_cy = cy
        self._prev_vel = (vx, vy)
        self.history.append(state)
        self.trajectory.append((cx, cy))
        return state

    def _attempt_vector_reid(
        self,
        tracks: List[Track],
        frame: Optional[np.ndarray],
        frame_shape: Tuple[int, int],
    ) -> Optional[Track]:
        """Re-acquire the target using predicted position and vector cosine similarity."""
        if self._prev_cx is None or self._prev_cy is None or self._target_vector is None:
            return None

        dt = (self.lost_frames + 1) / self.fps
        pred_x = self._prev_cx + self._prev_vel[0] * dt
        pred_y = self._prev_cy + self._prev_vel[1] * dt
        radius = self.reid_search_radius_px * (1.0 + 0.1 * min(self.lost_frames, 10))

        best_track: Optional[Track] = None
        best_sim = self.reid_similarity_threshold

        for trk in tracks:
            tx = (trk.bbox[0] + trk.bbox[2]) * 0.5
            ty = (trk.bbox[1] + trk.bbox[3]) * 0.5
            if math.hypot(tx - pred_x, ty - pred_y) > radius:
                continue
            cand_vec = compute_appearance_vector(frame, trk.bbox, frame_shape)
            sim = cosine_similarity(self._target_vector, cand_vec)
            if sim > best_sim:
                best_sim = sim
                best_track = trk

        return best_track

    def export_csv(self, output_path: str | Path) -> Path:
        """Save per-frame target telemetry to a CSV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "track_id", "class", "cx", "cy", "dx", "dy", "distance_px", "angle_deg", "direction", "speed_px_s"]
            )
            for s in self.history:
                writer.writerow(
                    [
                        s.frame_idx,
                        s.track_id,
                        s.class_name,
                        f"{s.cx:.2f}",
                        f"{s.cy:.2f}",
                        f"{s.dx:.2f}",
                        f"{s.dy:.2f}",
                        f"{s.step_distance:.2f}",
                        f"{s.angle_deg:.1f}",
                        s.cardinal_dir,
                        f"{s.speed_px_s:.2f}",
                    ]
                )
        return path


def correlate_target_across_video(
    frames: List[np.ndarray],
    all_tracks: List[List[Track]],
    target_id: int,
    fps: float,
    ema_alpha: float = 0.30,
    min_move_px: float = 1.5,
    max_lost_frames: int = 30,
    reid_similarity_threshold: float = 0.65,
    reid_search_radius_px: float = 120.0,
) -> Tuple[TargetKinematics, List[Tuple[Optional[TargetState], int]]]:
    """Correlate a selected target ID across every frame of the whole video."""
    kinematics = TargetKinematics(
        target_id=target_id,
        fps=fps,
        ema_alpha=ema_alpha,
        min_move_px=min_move_px,
        max_lost_frames=max_lost_frames,
        reid_similarity_threshold=reid_similarity_threshold,
        reid_search_radius_px=reid_search_radius_px,
    )
    correlated_states: List[Tuple[Optional[TargetState], int]] = []
    for idx, (frame, tracks) in enumerate(zip(frames, all_tracks)):
        state = kinematics.update(idx, tracks, frame=frame)
        correlated_states.append((state, kinematics.lost_frames))
    return kinematics, correlated_states

