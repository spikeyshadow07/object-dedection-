"""YOLO-based object detection and class filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single detected object in a frame."""

    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


class ObjectDetector:
    """Wraps Ultralytics YOLO for per-frame object detection and classification."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        target_classes: Optional[Iterable[str]] = None,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = None if device == "auto" else device
        self.target_classes: Optional[Set[str]] = (
            {c.lower() for c in target_classes} if target_classes else None
        )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run object detection on a single BGR frame."""
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results)

    def _parse_results(self, results) -> List[Detection]:
        detections: List[Detection] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or {}
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            cls_name = str(names.get(int(cls_id), str(cls_id))).lower()
            if self.target_classes and cls_name not in self.target_classes:
                continue
            detections.append(
                Detection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=cls_name,
                )
            )
        return detections
