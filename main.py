"""CLI entry point for Object-Specific Movement Detection and Tracking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import yaml

from src.kinematics import TargetKinematics, correlate_target_across_video
from src.selector import select_target_cli, select_target_gui
from src.tracker import ObjectTracker, Track
from src.video_io import VideoReader, VideoWriter
from src.visualizer import draw_tracking_frame, save_summary_plots


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Object-Specific Movement Detection and Tracking")
    parser.add_argument("--video", required=True, help="Path to input video file (or webcam index like 0)")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--target-id", type=int, default=None, help="Pre-selected target ID (skips interactive UI)")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV display windows")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output video, plots, and CSV")
    return parser.parse_args()


def _select_id(
    frame: np.ndarray,
    tracks: List[Track],
    target_id: Optional[int],
    headless: bool,
) -> Optional[int]:
    if target_id is not None:
        return target_id
    if headless:
        return select_target_cli(tracks)
    return select_target_gui(frame, tracks)


def _run_video_file_pipeline(
    source: str,
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    tracker: ObjectTracker,
    out_dir: Path,
    stem: str,
) -> None:
    """Split pre-frame processing, full-video tracking, correlation, and final rendering."""
    vid_cfg = cfg["video"]
    trk_cfg = cfg["tracker"]
    kin_cfg = cfg["kinematics"]
    ui_cfg = cfg["ui"]

    # Stage 1: Extract & preprocess all frames of the whole video
    with VideoReader(
        source=source,
        resize_width=vid_cfg.get("resize_width"),
        resize_height=vid_cfg.get("resize_height"),
        denoise=bool(vid_cfg.get("denoise", False)),
        normalize_contrast=bool(vid_cfg.get("normalize_contrast", False)),
    ) as reader:
        meta = reader.metadata
        frames = reader.extract_all_frames()

    if not frames:
        print("No frames found in video.")
        return

    # Stage 2: Detect & track objects across all preprocessed frames
    all_tracks: List[List[Track]] = [tracker.update(f) for f in frames]

    first_det_idx = next((i for i, trks in enumerate(all_tracks) if trks), None)
    if first_det_idx is None:
        print("No target objects detected in the video.")
        return

    chosen_id = _select_id(frames[first_det_idx], all_tracks[first_det_idx], args.target_id, args.headless)
    if chosen_id is None:
        print("Selection cancelled. Exiting.")
        return

    # Stage 3: Correlate the selected target across the whole video
    kinematics, correlated = correlate_target_across_video(
        frames=frames,
        all_tracks=all_tracks,
        target_id=chosen_id,
        fps=meta.fps,
        ema_alpha=kin_cfg["ema_alpha"],
        min_move_px=kin_cfg["min_move_px"],
        max_lost_frames=trk_cfg["max_lost_frames"],
        reid_similarity_threshold=trk_cfg["reid_similarity_threshold"],
        reid_search_radius_px=trk_cfg["reid_search_radius_px"],
    )

    # Stage 4: Render final correlated video
    debug_mode = bool(ui_cfg.get("debug_mode", False))
    show_others = bool(ui_cfg.get("show_other_objects", False))
    save_video = bool(vid_cfg.get("save_video", True))
    writer: Optional[VideoWriter] = (
        VideoWriter(out_dir / "videos" / f"{stem}_tracked.mp4", meta.width, meta.height, meta.fps)
        if save_video
        else None
    )

    trail_points: List[tuple[float, float]] = []
    try:
        for frame, tracks, (state, lost_frames) in zip(frames, all_tracks, correlated):
            if state is not None:
                trail_points.append((state.cx, state.cy))
            annotated = draw_tracking_frame(
                frame=frame,
                state=state,
                trajectory=trail_points,
                lost_frames=lost_frames,
                trail_length=kin_cfg["trail_length"],
                other_tracks=tracks,
                show_other_objects=show_others,
                debug_mode=debug_mode,
            )
            if writer:
                writer.write(annotated)
            if not args.headless:
                cv2.imshow("Object Movement Tracker", annotated)
                key = cv2.waitKey(max(1, int(1000 / max(meta.fps, 1.0)))) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("d"):
                    debug_mode = not debug_mode
    finally:
        if writer:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    _export_outputs(kinematics, meta.fps, out_dir, stem, save_video)


def _run_webcam_pipeline(
    source: int,
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    tracker: ObjectTracker,
    out_dir: Path,
    stem: str,
) -> None:
    """Real-time streaming pipeline for live webcam input."""
    vid_cfg = cfg["video"]
    trk_cfg = cfg["tracker"]
    kin_cfg = cfg["kinematics"]
    ui_cfg = cfg["ui"]

    with VideoReader(
        source=source,
        resize_width=vid_cfg.get("resize_width"),
        resize_height=vid_cfg.get("resize_height"),
    ) as reader:
        meta = reader.metadata
        save_video = bool(vid_cfg.get("save_video", True))
        writer = (
            VideoWriter(out_dir / "videos" / f"{stem}_tracked.mp4", meta.width, meta.height, meta.fps)
            if save_video
            else None
        )
        kinematics: Optional[TargetKinematics] = None
        debug_mode = bool(ui_cfg.get("debug_mode", False))
        show_others = bool(ui_cfg.get("show_other_objects", False))

        try:
            for frame_idx, frame in reader:
                t0 = time.perf_counter()
                tracks = tracker.update(frame)

                if kinematics is None:
                    if not tracks:
                        if writer:
                            writer.write(frame)
                        continue
                    chosen_id = _select_id(frame, tracks, args.target_id, args.headless)
                    if chosen_id is None:
                        break
                    kinematics = TargetKinematics(
                        target_id=chosen_id,
                        fps=meta.fps,
                        ema_alpha=kin_cfg["ema_alpha"],
                        min_move_px=kin_cfg["min_move_px"],
                        max_lost_frames=trk_cfg["max_lost_frames"],
                        reid_similarity_threshold=trk_cfg["reid_similarity_threshold"],
                        reid_search_radius_px=trk_cfg["reid_search_radius_px"],
                    )

                state = kinematics.update(frame_idx, tracks, frame=frame)
                fps_actual = 1.0 / max(1e-6, time.perf_counter() - t0)
                annotated = draw_tracking_frame(
                    frame=frame,
                    state=state,
                    trajectory=kinematics.trajectory,
                    lost_frames=kinematics.lost_frames,
                    trail_length=kin_cfg["trail_length"],
                    other_tracks=tracks,
                    show_other_objects=show_others,
                    debug_mode=debug_mode,
                    fps_actual=fps_actual,
                )
                if writer:
                    writer.write(annotated)
                if not args.headless:
                    cv2.imshow("Object Movement Tracker", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("d"):
                        debug_mode = not debug_mode
        finally:
            if writer:
                writer.release()
            if not args.headless:
                cv2.destroyAllWindows()

        if kinematics and kinematics.history:
            _export_outputs(kinematics, meta.fps, out_dir, stem, save_video)


def _export_outputs(
    kinematics: TargetKinematics,
    fps: float,
    out_dir: Path,
    stem: str,
    save_video: bool,
) -> None:
    if not kinematics.history:
        return
    csv_path = kinematics.export_csv(out_dir / "logs" / f"{stem}_telemetry.csv")
    plot_path = save_summary_plots(kinematics.history, fps=fps, output_path=out_dir / "plots" / f"{stem}_summary.png")
    print(f"Saved telemetry CSV : {csv_path}")
    if plot_path:
        print(f"Saved summary plot  : {plot_path}")
    if save_video:
        print(f"Saved tracked video : {out_dir / 'videos' / f'{stem}_tracked.mp4'}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    trk_cfg = cfg["tracker"]

    tracker = ObjectTracker(
        weights=model_cfg["weights"],
        tracker_type=trk_cfg["type"],
        conf_threshold=model_cfg["conf_threshold"],
        iou_threshold=model_cfg["iou_threshold"],
        target_classes=model_cfg.get("target_classes"),
        device=model_cfg.get("device", "auto"),
    )

    out_dir = Path(args.output_dir)
    if args.video.isdigit():
        _run_webcam_pipeline(int(args.video), cfg, args, tracker, out_dir, f"cam_{args.video}")
    else:
        _run_video_file_pipeline(args.video, cfg, args, tracker, out_dir, Path(args.video).stem)


if __name__ == "__main__":
    main()
