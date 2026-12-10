"""Multi-object tracking with ByteTrack / BoT-SORT via Ultralytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class Track:
    """Tracked object with a persistent unique ID."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


class ObjectTracker:
    """Runs YOLO detection + ByteTrack/BoT-SORT tracking per frame."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        tracker_type: str = "bytetrack",
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        target_classes: Optional[Iterable[str]] = None,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.tracker_cfg = f"{tracker_type.lower()}.yaml"
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = None if device == "auto" else device
        self.target_classes: Optional[Set[str]] = (
            {c.lower() for c in target_classes} if target_classes else None
        )

    def update(self, frame: np.ndarray) -> List[Track]:
        """Detect and track objects in a single BGR frame."""
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_cfg,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        return self._parse_tracks(results)

    def _parse_tracks(self, results) -> List[Track]:
        tracks: List[Track] = []
        if not results:
            return tracks

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return tracks

        names = result.names or {}
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, tid, conf, cls_id in zip(xyxy, ids, confs, clss):
            cls_name = str(names.get(int(cls_id), str(cls_id))).lower()
            if self.target_classes and cls_name not in self.target_classes:
                continue
            tracks.append(
                Track(
                    track_id=int(tid),
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=cls_name,
                )
            )
        return tracks
