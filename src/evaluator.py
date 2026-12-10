"""Tracking accuracy evaluation (MOTA, Precision, Recall, IDSW, IDF1)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

BBox = Tuple[float, float, float, float]
FrameObjects = Dict[int, BBox]  # {object_id: (x1, y1, x2, y2)}


@dataclass(frozen=True)
class EvaluationMetrics:
    """Summary metrics for multi-object or single-object tracking evaluation."""

    mota: float
    idf1: float
    precision: float
    recall: float
    id_switches: int
    total_gt: int
    total_tp: int
    total_fp: int
    total_fn: int


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union for two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_mot_ground_truth(gt_path: str | Path) -> Dict[int, FrameObjects]:
    """Load MOTChallenge-format ground truth (frame, id, x, y, w, h, ...)."""
    frames: Dict[int, FrameObjects] = defaultdict(dict)
    with Path(gt_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_idx = int(float(parts[0])) - 1
            obj_id = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            frames[frame_idx][obj_id] = (x, y, x + w, y + h)
    return dict(frames)


def evaluate_tracking(
    gt_frames: Dict[int, FrameObjects],
    pred_frames: Dict[int, FrameObjects],
    iou_threshold: float = 0.50,
) -> EvaluationMetrics:
    """Evaluate predictions against ground truth using Hungarian IoU matching."""
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))
    last_match: Dict[int, int] = {}
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0

    for frame_idx in all_frames:
        gt_objs = gt_frames.get(frame_idx, {})
        pred_objs = pred_frames.get(frame_idx, {})
        gt_ids = list(gt_objs.keys())
        pred_ids = list(pred_objs.keys())

        total_gt += len(gt_ids)
        total_pred += len(pred_ids)

        if not gt_ids or not pred_ids:
            total_fn += len(gt_ids)
            total_fp += len(pred_ids)
            continue

        cost = np.ones((len(gt_ids), len(pred_ids)), dtype=float)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                iou = compute_iou(gt_objs[gid], pred_objs[pid])
                if iou >= iou_threshold:
                    cost[i, j] = 1.0 - iou

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_gt = set()
        matched_pred = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] > 1.0 - iou_threshold:
                continue
            gid = gt_ids[r]
            pid = pred_ids[c]
            matched_gt.add(gid)
            matched_pred.add(pid)
            pair_counts[(gid, pid)] += 1

            if gid in last_match and last_match[gid] != pid:
                id_switches += 1
            last_match[gid] = pid

        tp = len(matched_gt)
        total_tp += tp
        total_fn += len(gt_ids) - tp
        total_fp += len(pred_ids) - len(matched_pred)

    mota = 1.0 - (total_fn + total_fp + id_switches) / total_gt if total_gt > 0 else 0.0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    # Global ID assignment for IDF1
    id_tp = 0
    if pair_counts:
        unique_gt = sorted({g for g, _ in pair_counts})
        unique_pred = sorted({p for _, p in pair_counts})
        g_idx = {g: i for i, g in enumerate(unique_gt)}
        p_idx = {p: j for j, p in enumerate(unique_pred)}
        score_mat = np.zeros((len(unique_gt), len(unique_pred)), dtype=float)
        for (g, p), cnt in pair_counts.items():
            score_mat[g_idx[g], p_idx[p]] = cnt
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        id_tp = int(sum(score_mat[r, c] for r, c in zip(r_ind, c_ind)))

    idf1 = (2.0 * id_tp) / (total_gt + total_pred) if (total_gt + total_pred) > 0 else 0.0

    return EvaluationMetrics(
        mota=mota,
        idf1=idf1,
        precision=precision,
        recall=recall,
        id_switches=id_switches,
        total_gt=total_gt,
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
    )
