"""Clean, minimal OpenCV UI overlay and post-run Matplotlib summary plots."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.kinematics import TargetState
from src.tracker import Track

ACCENT_BGR = (11, 158, 245)  # Selected Object Orange #F59E0B in BGR
TRAIL_BGR = (11, 158, 245)
ARROW_BGR = (212, 182, 6)    # Cyan #06B6D4 in BGR
OTHER_BGR = (94, 197, 34)    # Detection Green #22C55E in BGR


def draw_tracking_frame(
    frame: np.ndarray,
    state: Optional[TargetState],
    trajectory: List[Tuple[float, float]],
    lost_frames: int = 0,
    trail_length: int = 40,
    other_tracks: Optional[List[Track]] = None,
    show_other_objects: bool = False,
    debug_mode: bool = False,
    fps_actual: Optional[float] = None,
) -> np.ndarray:
    """Render a clean, minimal tracking overlay with a 3-line corner HUD."""
    canvas = frame.copy()

    if (show_other_objects or debug_mode) and other_tracks:
        active_id = state.track_id if state else None
        for trk in other_tracks:
            if trk.track_id == active_id:
                continue
            ox1, oy1, ox2, oy2 = map(int, trk.bbox)
            cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), OTHER_BGR, 1)
            otag = f"ID {trk.track_id}"
            (otw, oth), _ = cv2.getTextSize(otag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            op_y1 = max(0, oy1 - oth - 6)
            cv2.rectangle(canvas, (ox1, op_y1), (ox1 + otw + 8, oy1), (20, 28, 42), -1)
            cv2.putText(
                canvas,
                otag,
                (ox1 + 4, max(oth + 1, oy1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                OTHER_BGR,
                1,
                cv2.LINE_AA,
            )

    # Short fading trajectory trail
    recent = trajectory[-trail_length:] if trail_length > 0 else trajectory
    if len(recent) >= 2:
        n = len(recent)
        for i in range(1, n):
            alpha = i / n
            thickness = max(1, int(1 + 2 * alpha))
            color = tuple(int(c * (0.35 + 0.65 * alpha)) for c in TRAIL_BGR)
            p1 = (int(recent[i - 1][0]), int(recent[i - 1][1]))
            p2 = (int(recent[i][0]), int(recent[i][1]))
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

    if state is not None:
        x1, y1, x2, y2 = map(int, state.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), ACCENT_BGR, 2)

        # Compact pill label above bounding box
        label = f"ID {state.track_id} - {state.class_name.capitalize()}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        pill_y1 = max(0, y1 - th - 10)
        cv2.rectangle(canvas, (x1, pill_y1), (x1 + tw + 12, y1), ACCENT_BGR, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 6, max(th + 2, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

        # Single direction arrow from centroid
        ux, uy = state.unit_heading
        if ux != 0.0 or uy != 0.0:
            arrow_len = min(75.0, max(28.0, state.speed_px_s * 0.25))
            start = (int(state.cx), int(state.cy))
            end = (int(state.cx + ux * arrow_len), int(state.cy + uy * arrow_len))
            cv2.arrowedLine(canvas, start, end, ARROW_BGR, 2, cv2.LINE_AA, tipLength=0.28)

    _draw_compact_hud(canvas, state, lost_frames, debug_mode, fps_actual)
    return canvas


def _draw_compact_hud(
    canvas: np.ndarray,
    state: Optional[TargetState],
    lost_frames: int,
    debug_mode: bool,
    fps_actual: Optional[float],
) -> None:
    """Draw a minimal semi-transparent 3-line HUD in the top-left corner."""
    if state is not None:
        dir_text = (
            f"{state.cardinal_dir} ({state.angle_deg:.0f} deg)"
            if state.cardinal_dir != "Stationary"
            else "Stationary"
        )
        lines = [
            f"Target : ID {state.track_id} ({state.class_name.capitalize()})",
            f"Speed  : {state.speed_px_s:.1f} px/s  |  {dir_text}",
            f"Move   : dX {state.dx:+.1f} px, dY {state.dy:+.1f} px",
        ]
    else:
        lines = [
            f"Target : Lost ({lost_frames} frames)",
            "Speed  : --",
            "Move   : --",
        ]

    if debug_mode and fps_actual is not None:
        lines.append(f"Debug  : {fps_actual:.1f} FPS")

    pad_x, pad_y = 12, 10
    line_h = 22
    box_w = 340
    box_h = pad_y * 2 + line_h * len(lines)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    for idx, text in enumerate(lines):
        y = 12 + pad_y + 15 + idx * line_h
        cv2.putText(
            canvas,
            text,
            (12 + pad_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )


def save_summary_plots(
    history: List[TargetState],
    fps: float,
    output_path: str | Path,
) -> Optional[Path]:
    """Generate a clean 2-panel Matplotlib summary (2D Trajectory + Speed vs. Time)."""
    if not history:
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    xs = np.array([s.cx for s in history], dtype=float)
    ys = np.array([s.cy for s in history], dtype=float)
    times = np.array([s.frame_idx / max(fps, 1.0) for s in history], dtype=float)
    speeds = np.array([s.speed_px_s for s in history], dtype=float)
    dxs = np.array([s.dx for s in history], dtype=float)
    dys = np.array([s.dy for s in history], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel 1: 2D Trajectory + sparse direction arrows
    ax1.plot(xs, ys, color="#0097A7", linewidth=2.0, label="Trajectory")
    ax1.scatter(xs[0], ys[0], color="#2E7D32", s=55, zorder=5, label="Start")
    ax1.scatter(xs[-1], ys[-1], color="#C62828", s=55, zorder=5, label="End")

    step = max(1, len(xs) // 12)
    ax1.quiver(
        xs[::step],
        ys[::step],
        dxs[::step],
        dys[::step],
        angles="xy",
        scale_units="xy",
        scale=0.35,
        color="#006064",
        alpha=0.65,
        width=0.004,
    )
    ax1.invert_yaxis()
    ax1.set_title(f"Object Trajectory (ID {history[0].track_id})", fontsize=11, pad=10)
    ax1.set_xlabel("X Position (px)")
    ax1.set_ylabel("Y Position (px)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=9)

    # Panel 2: Speed vs Time
    ax2.plot(times, speeds, color="#1565C0", linewidth=2.0)
    ax2.fill_between(times, speeds, color="#1565C0", alpha=0.12)
    ax2.set_title("Movement Speed Over Time", fontsize=11, pad=10)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Speed (px/s)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
