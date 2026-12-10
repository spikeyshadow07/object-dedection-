# Object-Specific Movement Detection and Tracking

A Python system using **OpenCV**, **YOLO**, **ByteTrack / BoT-SORT**, **NumPy**, and **Matplotlib** to detect multiple objects in a video, assign unique IDs, let the user select a specific object, and track only that object's displacement, direction, speed, and trajectory.

## Project Structure

- [configs/default.yaml](configs/default.yaml) — Model weights, tracker type, and UI/kinematics settings
- [src/video_io.py](src/video_io.py) — Video frame extraction, resizing, and MP4 export
- [src/detector.py](src/detector.py) — YOLO detection and class filtering
- [src/tracker.py](src/tracker.py) — Multi-object tracking (ByteTrack / BoT-SORT)
- [src/selector.py](src/selector.py) — Clean click-to-select GUI and CLI target selection
- [src/kinematics.py](src/kinematics.py) — Single-object isolation, $\Delta x / \Delta y$, angle, speed, vector Re-ID, and CSV export
- [src/visualizer.py](src/visualizer.py) — Minimal OpenCV overlay + 3-line HUD and 2-panel Matplotlib summary
- [src/evaluator.py](src/evaluator.py) — MOTA, IDF1, Precision, Recall, and ID-switch evaluation
- [main.py](main.py) — CLI entry point

## Usage

```bash
# Interactive mode (click an object on the first frame)
python main.py --video data/raw/sample.mp4

# Headless / pre-selected target ID
python main.py --video data/raw/sample.mp4 --target-id 4 --headless
```

During playback, press `D` to toggle debug info or `Q` / `ESC` to stop.
