"""Video input/output utilities for frame extraction and annotated export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata for an open video stream."""

    width: int
    height: int
    fps: float
    frame_count: int


def preprocess_frame(
    frame: np.ndarray,
    target_size: Optional[Tuple[int, int]] = None,
    denoise: bool = False,
    normalize_contrast: bool = False,
) -> np.ndarray:
    """Apply pre-frame preprocessing: resize, optional denoising, and CLAHE contrast."""
    out = frame
    if target_size is not None and (out.shape[1], out.shape[0]) != target_size:
        out = cv2.resize(out, target_size, interpolation=cv2.INTER_AREA)
    if denoise:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if normalize_contrast:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out


class VideoReader:
    """Reads and preprocesses video frames sequentially or in batch."""

    def __init__(
        self,
        source: str | int,
        resize_width: Optional[int] = None,
        resize_height: Optional[int] = None,
        denoise: bool = False,
        normalize_contrast: bool = False,
    ) -> None:
        self.source = source
        self.denoise = denoise
        self.normalize_contrast = normalize_contrast
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {source}")

        orig_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if raw_fps > 0 else 30.0
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self._target_size: Optional[Tuple[int, int]] = None
        if resize_width and resize_height and (orig_w != resize_width or orig_h != resize_height):
            self._target_size = (resize_width, resize_height)
            out_w, out_h = resize_width, resize_height
        else:
            out_w, out_h = orig_w, orig_h

        self.metadata = VideoMetadata(
            width=out_w,
            height=out_h,
            fps=fps,
            frame_count=frame_count,
        )

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield idx, preprocess_frame(
                frame,
                target_size=self._target_size,
                denoise=self.denoise,
                normalize_contrast=self.normalize_contrast,
            )
            idx += 1

    def extract_all_frames(self) -> list[np.ndarray]:
        """Extract and preprocess all frames from the video."""
        return [frame for _, frame in self]

    def release(self) -> None:
        if self.cap.isOpened():
            self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class VideoWriter:
    """Writes annotated frames to an MP4 output file."""

    def __init__(self, output_path: str | Path, width: int, height: int, fps: float) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        for codec in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
            if writer.isOpened():
                self._writer = writer
                break
            writer.release()
        if self._writer is None or not self._writer.isOpened():
            raise RuntimeError(f"Failed to create video writer at {self.output_path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer.isOpened():
            self._writer.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
