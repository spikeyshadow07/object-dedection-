"""FastAPI backend running live per-frame YOLO detection, object splitting, and tracking."""

from __future__ import annotations

import base64
import csv
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import cv2
import numpy as np
import yaml
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from main import load_config
from src.kinematics import TargetKinematics
from src.tracker import ObjectTracker, Track
from src.video_io import VideoReader, VideoWriter
from src.visualizer import draw_tracking_frame, save_summary_plots

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Object Movement Tracker")

# Session store holding video path, metadata, active target, and live telemetry
SESSIONS: Dict[str, Dict[str, Any]] = {}


def _encode_jpg_b64(image: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _split_target_crop(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Split (crop) the YOLO-detected object region from the frame."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    pad_x = max(8, int((x2 - x1) * 0.12))
    pad_y = max(8, int((y2 - y1) * 0.12))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w_img, x2 + pad_x)
    cy2 = min(h_img, y2 + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


def _init_session_from_video(
    session_id: str,
    video_path: Path,
    denoise: bool = False,
    normalize_contrast: bool = False,
    resize_width: int = 1280,
    resize_height: int = 720,
) -> Dict[str, Any]:
    """Apply pre-image processing, run YOLO on initial frames, and register a session."""
    cfg = load_config(BASE_DIR / "configs" / "default.yaml")
    model_cfg = cfg["model"]
    trk_cfg = cfg["tracker"]

    use_w = resize_width if resize_width > 0 else None
    use_h = resize_height if resize_height > 0 else None

    tracker = ObjectTracker(
        weights=model_cfg["weights"],
        tracker_type=trk_cfg["type"],
        conf_threshold=model_cfg["conf_threshold"],
        iou_threshold=model_cfg["iou_threshold"],
        target_classes=model_cfg.get("target_classes"),
        device=model_cfg.get("device", "auto"),
    )

    preview_frame = None
    preview_tracks: List[Track] = []
    yolo_init_frames = 0
    with VideoReader(
        source=str(video_path),
        resize_width=use_w,
        resize_height=use_h,
        denoise=denoise,
        normalize_contrast=normalize_contrast,
    ) as reader:
        meta = reader.metadata
        for _, frame in reader:
            yolo_init_frames += 1
            tracks = tracker.update(frame)
            if preview_frame is None:
                preview_frame = frame
            if tracks:
                preview_frame = frame
                preview_tracks = tracks
                break

    if preview_frame is None:
        raise HTTPException(status_code=400, detail="Could not read any frames from the video.")

    preproc_tags = [f"{meta.width}x{meta.height}"]
    if denoise:
        preproc_tags.append("Denoise")
    if normalize_contrast:
        preproc_tags.append("CLAHE")
    preproc_summary = " · ".join(preproc_tags)

    SESSIONS[session_id] = {
        "video_path": video_path,
        "width": meta.width,
        "height": meta.height,
        "fps": meta.fps,
        "total_frames": max(1, meta.frame_count),
        "resize_width": use_w,
        "resize_height": use_h,
        "denoise": denoise,
        "normalize_contrast": normalize_contrast,
        "preproc_summary": preproc_summary,
        "active_target_id": None,
        "analyzing": False,
        "frames_tracks": [],
        "live": {"done": False, "frame": 0, "total_frames": max(1, meta.frame_count)},
    }

    return {
        "session_id": session_id,
        "video_url": f"/api/video/{session_id}",
        "width": meta.width,
        "height": meta.height,
        "fps": round(meta.fps, 1),
        "total_frames": max(1, meta.frame_count),
        "yolo_init_frames": yolo_init_frames,
        "preproc_summary": preproc_summary,
        "frame_b64": _encode_jpg_b64(preview_frame),
        "tracks": [
            {
                "id": t.track_id,
                "class_name": t.class_name,
                "bbox": list(t.bbox),
                "confidence": round(t.confidence, 3),
            }
            for t in preview_tracks
        ],
    }


def _index_session_frames(session_id: str) -> None:
    """Run YOLO + ByteTrack across all frames of an uploaded session in background."""
    session = SESSIONS.get(session_id)
    if not session:
        return
    session["analyzing"] = True
    try:
        cfg = load_config(BASE_DIR / "configs" / "default.yaml")
        model_cfg = cfg["model"]
        trk_cfg = cfg["tracker"]
        bg_tracker = ObjectTracker(
            weights=model_cfg["weights"],
            tracker_type=trk_cfg["type"],
            conf_threshold=model_cfg["conf_threshold"],
            iou_threshold=model_cfg["iou_threshold"],
            target_classes=model_cfg.get("target_classes"),
            device=model_cfg.get("device", "auto"),
        )
        indexed: List[List[List[Any]]] = []
        with VideoReader(
            source=str(session["video_path"]),
            resize_width=session.get("resize_width"),
            resize_height=session.get("resize_height"),
            denoise=bool(session.get("denoise", False)),
            normalize_contrast=bool(session.get("normalize_contrast", False)),
        ) as reader:
            for _, frame in reader:
                tracks = bg_tracker.update(frame)
                indexed.append(
                    [
                        [
                            int(t.track_id),
                            t.class_name,
                            round(t.bbox[0], 1),
                            round(t.bbox[1], 1),
                            round(t.bbox[2], 1),
                            round(t.bbox[3], 1),
                            round(t.confidence, 3),
                        ]
                        for t in tracks
                    ]
                )
                session["frames_tracks"] = indexed
    finally:
        session["analyzing"] = False


@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    denoise: bool = Form(False),
    normalize_contrast: bool = Form(False),
    resize_width: int = Form(1280),
    resize_height: int = Form(720),
) -> Dict[str, Any]:
    """Save video, apply pre-image processing, and run YOLO on initial frames."""
    session_id = uuid.uuid4().hex[:10]
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{session_id}{suffix}"
    video_path.write_bytes(await file.read())
    result = _init_session_from_video(
        session_id=session_id,
        video_path=video_path,
        denoise=denoise,
        normalize_contrast=normalize_contrast,
        resize_width=resize_width,
        resize_height=resize_height,
    )
    threading.Thread(target=_index_session_frames, args=(session_id,), daemon=True).start()
    return result


@app.post("/api/demo")
def start_demo_session() -> Dict[str, Any]:
    """Initialize a real tracking session from the built-in landing demo video."""
    demo_path = FRONTEND_DIR / "demo.mp4"
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail="Demo video not found.")
    session_id = uuid.uuid4().hex[:10]
    return _init_session_from_video(
        session_id=session_id,
        video_path=demo_path,
        denoise=False,
        normalize_contrast=False,
        resize_width=0,
        resize_height=0,
    )


@app.post("/api/switch/{session_id}/{target_id}")
def switch_live_target(session_id: str, target_id: int) -> Dict[str, Any]:
    """Switch the tracked object ID live while YOLO processes incoming frames."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    session["active_target_id"] = target_id
    return {"session_id": session_id, "active_target_id": target_id}


@app.get("/api/stream/{session_id}/{target_id}")
def stream_live_tracking(session_id: str, target_id: int) -> StreamingResponse:
    """Run YOLO engine per-frame, split target crop, track, and stream live MJPEG."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    cfg = load_config(BASE_DIR / "configs" / "default.yaml")
    model_cfg = cfg["model"]
    trk_cfg = cfg["tracker"]
    vid_cfg = cfg["video"]
    kin_cfg = cfg["kinematics"]

    fps = session["fps"]
    total_frames = session["total_frames"]
    session["active_target_id"] = target_id

    out_video_name = f"{session_id}_tracked.mp4"
    out_video_path = OUTPUT_DIR / "videos" / out_video_name
    out_csv_name = f"{session_id}_telemetry.csv"
    out_plot_name = f"{session_id}_summary.png"

    tracker = ObjectTracker(
        weights=model_cfg["weights"],
        tracker_type=trk_cfg["type"],
        conf_threshold=model_cfg["conf_threshold"],
        iou_threshold=model_cfg["iou_threshold"],
        target_classes=model_cfg.get("target_classes"),
        device=model_cfg.get("device", "auto"),
    )

    def _new_kinematics(tid: int) -> TargetKinematics:
        return TargetKinematics(
            target_id=tid,
            fps=fps,
            ema_alpha=kin_cfg["ema_alpha"],
            min_move_px=kin_cfg["min_move_px"],
            max_lost_frames=trk_cfg["max_lost_frames"],
            reid_similarity_threshold=trk_cfg["reid_similarity_threshold"],
            reid_search_radius_px=trk_cfg["reid_search_radius_px"],
        )

    def _generate() -> Iterator[bytes]:
        current_tid = target_id
        kinematics = _new_kinematics(current_tid)
        all_history = []

        session["live"] = {
            "done": False,
            "frame": 0,
            "yolo_frames_processed": 0,
            "total_frames": total_frames,
            "preproc_summary": session.get("preproc_summary", f"{session['width']}x{session['height']}"),
            "width": session["width"],
            "height": session["height"],
            "fps": round(fps, 1),
            "engine_fps": 0.0,
            "target_id": current_tid,
            "target_class": "Object",
            "speed_px_s": 0.0,
            "direction": "Stationary",
            "angle_deg": 0.0,
            "dx": 0.0,
            "dy": 0.0,
            "crop_size": "--",
            "target_crop_b64": None,
            "objects_in_frame": 0,
            "frame_objects": [],
            "speed_history": [],
            "trajectory_history": [],
        }

        with VideoReader(
            source=str(session["video_path"]),
            resize_width=session.get("resize_width"),
            resize_height=session.get("resize_height"),
            denoise=bool(session.get("denoise", False)),
            normalize_contrast=bool(session.get("normalize_contrast", False)),
        ) as reader, VideoWriter(out_video_path, session["width"], session["height"], fps) as writer:
            for idx, frame in reader:
                t0 = time.perf_counter()

                # Live target switching check
                requested_tid = session.get("active_target_id")
                if requested_tid is not None and requested_tid != current_tid:
                    current_tid = requested_tid
                    kinematics = _new_kinematics(current_tid)
                    session["live"]["speed_history"] = []
                    session["live"]["trajectory_history"] = []

                # Run YOLO engine + tracker on this frame
                tracks = tracker.update(frame)
                state = kinematics.update(idx, tracks, frame=frame)
                if state is not None:
                    all_history.append(state)

                annotated = draw_tracking_frame(
                    frame=frame,
                    state=state,
                    trajectory=kinematics.trajectory,
                    lost_frames=kinematics.lost_frames,
                    trail_length=kin_cfg["trail_length"],
                    other_tracks=tracks,
                    show_other_objects=True,
                    debug_mode=False,
                )
                writer.write(annotated)

                elapsed = max(1e-6, time.perf_counter() - t0)
                live_data = session["live"]
                live_data["frame"] = idx + 1
                live_data["yolo_frames_processed"] = idx + 1
                live_data["target_id"] = current_tid
                live_data["engine_fps"] = round(1.0 / elapsed, 1)
                live_data["objects_in_frame"] = len(tracks)
                live_data["frame_objects"] = [
                    {
                        "id": t.track_id,
                        "class_name": t.class_name,
                        "bbox": list(t.bbox),
                        "confidence": round(t.confidence, 3),
                    }
                    for t in tracks
                ]

                if state is not None:
                    crop = _split_target_crop(frame, state.bbox)
                    if crop is not None:
                        live_data["target_crop_b64"] = _encode_jpg_b64(crop, quality=80)
                        live_data["crop_size"] = f"{crop.shape[1]}x{crop.shape[0]} px"

                    live_data.update(
                        {
                            "target_class": state.class_name.capitalize(),
                            "speed_px_s": round(state.speed_px_s, 1),
                            "direction": state.cardinal_dir,
                            "angle_deg": round(state.angle_deg, 0),
                            "dx": round(state.dx, 1),
                            "dy": round(state.dy, 1),
                        }
                    )
                    live_data["speed_history"].append(round(state.speed_px_s, 1))
                    live_data["trajectory_history"].append([round(state.cx, 1), round(state.cy, 1)])
                else:
                    live_data["direction"] = f"Lost ({kinematics.lost_frames}f)"

                ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                    )

        kinematics.history = all_history
        kinematics.export_csv(OUTPUT_DIR / "logs" / out_csv_name)
        save_summary_plots(all_history, fps, OUTPUT_DIR / "plots" / out_plot_name)

        speeds = [s.speed_px_s for s in all_history]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        dirs = [s.cardinal_dir for s in all_history if s.cardinal_dir != "Stationary"]
        primary_dir = max(set(dirs), key=dirs.count) if dirs else "Stationary"

        session["live"].update(
            {
                "done": True,
                "avg_speed_px_s": round(avg_speed, 1),
                "primary_direction": primary_dir,
                "video_url": f"/outputs/videos/{out_video_name}",
                "csv_url": f"/outputs/logs/{out_csv_name}",
                "plot_url": f"/outputs/plots/{out_plot_name}",
            }
        )

    return StreamingResponse(_generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status/{session_id}")
def get_live_status(session_id: str) -> Dict[str, Any]:
    """Return live YOLO processing details, target crop, and graph series."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session.get("live", {"done": False})


@app.get("/api/tracks/{session_id}")
def get_session_tracks(session_id: str) -> Dict[str, Any]:
    """Return incrementally indexed YOLO+ByteTrack frame tracks for a session."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    frames = session.get("frames_tracks", [])
    return {
        "analyzing": bool(session.get("analyzing", False)),
        "analyzed_frames": len(frames),
        "total_frames": session["total_frames"],
        "width": session["width"],
        "height": session["height"],
        "fps": round(session["fps"], 2),
        "frames": frames,
    }


@app.get("/api/video/{session_id}")
def get_session_video(session_id: str) -> FileResponse:
    """Serve the original video associated with a tracking session."""
    session = SESSIONS.get(session_id)
    if not session or not Path(session["video_path"]).exists():
        raise HTTPException(status_code=404, detail="Session video not found.")
    return FileResponse(session["video_path"], media_type="video/mp4")


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    """Return current YAML configuration for detection, tracking, and kinematics."""
    return load_config(BASE_DIR / "configs" / "default.yaml")


@app.post("/api/config")
def update_config(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Update runtime configuration in configs/default.yaml."""
    cfg_path = BASE_DIR / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    for section in ("model", "tracker", "video", "kinematics", "ui"):
        if isinstance(payload.get(section), dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(payload[section])
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


@app.get("/api/dashboard")
def get_dashboard_summary() -> Dict[str, Any]:
    """Summarize recent outputs and active sessions for the VISIONTRACK AI dashboard."""
    logs_dir = OUTPUT_DIR / "logs"
    videos_dir = OUTPUT_DIR / "videos"
    history = []
    if logs_dir.exists():
        csv_files = sorted(logs_dir.glob("*_telemetry.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        for csv_path in csv_files[:8]:
            stem = csv_path.name.replace("_telemetry.csv", "")
            rows = 0
            target_id = "--"
            target_cls = "--"
            avg_speed = 0.0
            try:
                with csv_path.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    speeds = []
                    for r in reader:
                        rows += 1
                        target_id = r.get("track_id", target_id)
                        target_cls = r.get("class", target_cls)
                        speeds.append(float(r.get("speed_px_s", 0.0)))
                    if speeds:
                        avg_speed = sum(speeds) / len(speeds)
            except Exception:
                pass
            vid_exists = (videos_dir / f"{stem}_tracked.mp4").exists()
            history.append(
                {
                    "id": stem,
                    "frames": rows,
                    "target_id": target_id,
                    "target_class": target_cls,
                    "avg_speed_px_s": round(avg_speed, 1),
                    "csv_url": f"/outputs/logs/{csv_path.name}",
                    "video_url": f"/outputs/videos/{stem}_tracked.mp4" if vid_exists else None,
                    "plot_url": f"/outputs/plots/{stem}_summary.png"
                    if (OUTPUT_DIR / "plots" / f"{stem}_summary.png").exists()
                    else None,
                }
            )
    return {
        "active_sessions": len(SESSIONS),
        "history": history,
    }


app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
