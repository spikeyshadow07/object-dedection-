"""Unit and synthetic integration tests for the tracking pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluator import compute_iou, evaluate_tracking
from src.kinematics import TargetKinematics, angle_to_cardinal, correlate_target_across_video
from src.tracker import Track
from src.video_io import VideoReader, VideoWriter, preprocess_frame
from src.visualizer import draw_tracking_frame, save_summary_plots


class TestPipeline(unittest.TestCase):
    def test_kinematics_displacement_direction_and_speed(self) -> None:
        kin = TargetKinematics(target_id=7, fps=10.0, ema_alpha=1.0, min_move_px=1.5)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)

        # Frame 0: center (20, 100)
        s0 = kin.update(0, [Track(7, (10, 90, 30, 110), 0.9, 2, "car")], frame=frame)
        self.assertIsNotNone(s0)
        self.assertEqual(s0.cardinal_dir, "Stationary")

        # Frame 1: move +10 in X, -10 in Y -> center (30, 90) => NE (~45 deg)
        s1 = kin.update(1, [Track(7, (20, 80, 40, 100), 0.9, 2, "car")], frame=frame)
        self.assertIsNotNone(s1)
        self.assertAlmostEqual(s1.dx, 10.0)
        self.assertAlmostEqual(s1.dy, -10.0)
        self.assertAlmostEqual(s1.angle_deg, 45.0, places=2)
        self.assertEqual(s1.cardinal_dir, "NE")
        self.assertGreater(s1.speed_px_s, 140.0)

    def test_vector_reid_after_occlusion(self) -> None:
        kin = TargetKinematics(
            target_id=1,
            fps=10.0,
            reid_similarity_threshold=0.5,
            reid_search_radius_px=100.0,
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[40:80, 40:80] = (0, 200, 50)

        kin.update(0, [Track(1, (40, 40, 80, 80), 0.9, 0, "person")], frame=frame)
        # Occlusion frame
        lost = kin.update(1, [], frame=frame)
        self.assertIsNone(lost)
        self.assertEqual(kin.lost_frames, 1)

        # Reappears with new tracker ID 9 near predicted position
        frame2 = np.zeros((240, 320, 3), dtype=np.uint8)
        frame2[42:82, 45:85] = (0, 200, 50)
        reacq = kin.update(2, [Track(9, (45, 42, 85, 82), 0.9, 0, "person")], frame=frame2)
        self.assertIsNotNone(reacq)
        self.assertTrue(reacq.reacquired)
        self.assertEqual(kin.active_id, 9)

    def test_video_io_visualizer_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid_path = tmp_dir / "sample.mp4"
            with VideoWriter(vid_path, 320, 240, 10.0) as writer:
                for i in range(5):
                    f = np.zeros((240, 320, 3), dtype=np.uint8)
                    f[50:90, 20 + i * 10 : 60 + i * 10] = (255, 100, 0)
                    writer.write(f)

            kin = TargetKinematics(target_id=1, fps=10.0)
            with VideoReader(vid_path) as reader:
                self.assertEqual(reader.metadata.width, 320)
                for idx, frame in reader:
                    trk = Track(1, (20 + idx * 10, 50, 60 + idx * 10, 90), 0.95, 2, "car")
                    state = kin.update(idx, [trk], frame=frame)
                    vis = draw_tracking_frame(frame, state, kin.trajectory, kin.lost_frames)
                    self.assertEqual(vis.shape, (240, 320, 3))

            csv_out = kin.export_csv(tmp_dir / "telemetry.csv")
            plot_out = save_summary_plots(kin.history, 10.0, tmp_dir / "summary.png")
            self.assertTrue(csv_out.exists())
            self.assertIsNotNone(plot_out)
            self.assertTrue(plot_out.exists())

    def test_evaluator_metrics(self) -> None:
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        gt = {0: {1: (0, 0, 20, 20)}, 1: {1: (5, 0, 25, 20)}}
        pred = {0: {10: (0, 0, 20, 20)}, 1: {10: (5, 0, 25, 20)}}
        metrics = evaluate_tracking(gt, pred)
        self.assertAlmostEqual(metrics.mota, 1.0)
        self.assertAlmostEqual(metrics.idf1, 1.0)
        self.assertEqual(metrics.id_switches, 0)
        self.assertEqual(angle_to_cardinal(90.0), "N")

    def test_split_preprocess_and_full_video_correlation(self) -> None:
        raw_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(4)]
        preprocessed = [
            preprocess_frame(f, target_size=(320, 240), denoise=True, normalize_contrast=True)
            for f in raw_frames
        ]
        self.assertEqual(preprocessed[0].shape, (240, 320, 3))

        all_tracks = [
            [Track(3, (10 + i * 8, 50, 40 + i * 8, 90), 0.9, 2, "car")]
            for i in range(4)
        ]
        kin, correlated = correlate_target_across_video(
            frames=preprocessed,
            all_tracks=all_tracks,
            target_id=3,
            fps=10.0,
        )
        self.assertEqual(len(correlated), 4)
        self.assertEqual(len(kin.history), 4)
        self.assertTrue(all(state is not None for state, _ in correlated))


if __name__ == "__main__":
    unittest.main()
