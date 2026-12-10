"""Interactive and CLI target object ID selection."""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from src.tracker import Track


def select_target_gui(frame: np.ndarray, tracks: List[Track], window_name: str = "Select Target") -> Optional[int]:
    """Display a clean selection frame with ID-only boxes and let the user click a target."""
    if not tracks:
        return None

    preview = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2 = map(int, trk.bbox)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 229, 255), 2)
        label = f"ID {trk.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(preview, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), (0, 229, 255), -1)
        cv2.putText(preview, label, (x1 + 5, max(th + 2, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

    # Minimal top prompt bar
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (preview.shape[1], 36), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, preview, 0.28, 0, preview)
    cv2.putText(
        preview,
        "Click an object to track  |  ESC to cancel",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    selected_id: Optional[int] = None

    def _on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        nonlocal selected_id
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        candidates = []
        for trk in tracks:
            x1, y1, x2, y2 = trk.bbox
            if x1 <= x <= x2 and y1 <= y <= y2:
                area = (x2 - x1) * (y2 - y1)
                candidates.append((area, trk.track_id))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            selected_id = candidates[0][1]

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _on_mouse)

    while selected_id is None:
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC
            break

    cv2.destroyWindow(window_name)
    return selected_id


def select_target_cli(tracks: List[Track]) -> Optional[int]:
    """Prompt the user in the terminal to choose a detected track ID."""
    if not tracks:
        print("No objects detected to select.")
        return None

    print("\nDetected objects:")
    for trk in tracks:
        print(f"  ID {trk.track_id:<4} | {trk.class_name}")

    valid_ids = {trk.track_id for trk in tracks}
    while True:
        raw = input("Enter Target ID to track (or 'q' to quit): ").strip()
        if raw.lower() == "q":
            return None
        if raw.isdigit() and int(raw) in valid_ids:
            return int(raw)
        print(f"Invalid ID. Choose from: {sorted(valid_ids)}")
