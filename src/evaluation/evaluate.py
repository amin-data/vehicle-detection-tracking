# Evaluate YOLO11n and ByteTrack against UA-DETRAC using class-aware MOT metrics and Hungarian matching.

from __future__ import annotations

import argparse
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def parse_args():
    """Parse input, output, and evaluation configuration from the command line."""
    parser = argparse.ArgumentParser(
        description="Evaluate multi-object tracking predictions against UA-DETRAC ground truth."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/outputs/tracking_predictions.csv"),
        help="Tracking predictions CSV.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/annotations/ground_truth_eval.csv"),
        help="Filtered ground-truth CSV.",
    )
    parser.add_argument(
        "--ignored-regions",
        type=Path,
        default=Path("data/annotations/ignored_regions.csv"),
        help="Ignore-region CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/outputs/evaluation"),
        help="Directory for evaluation outputs.",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--ignore-threshold", type=float, default=0.5)
    parser.add_argument("--image-width", type=int, default=960)
    parser.add_argument("--image-height", type=int, default=540)
    parser.add_argument("--total-frames", type=int, default=2635)
    parser.add_argument("--classes", nargs="+", default=["car", "bus"])
    parser.add_argument(
        "--validate-reference",
        action="store_true",
        help="Assert that the results match the frozen MVI_40172 reference experiment.",
    )
    return parser.parse_args()


def validate_columns(dataframe, required_columns, name):
    """Raise a clear error when an input CSV is missing required columns."""
    missing = sorted(set(required_columns) - set(dataframe.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def clamp_boxes(boxes, image_width, image_height):
    """Clip XYXY boxes to the image boundaries before geometric calculations."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()

    if len(boxes) == 0:
        return boxes

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_height)
    return boxes


def calculate_iou_matrix(gt_boxes, pred_boxes, image_width, image_height):
    """Calculate pairwise IoU between ground-truth and predicted XYXY boxes."""
    gt_boxes = clamp_boxes(gt_boxes, image_width, image_height)
    pred_boxes = clamp_boxes(pred_boxes, image_width, image_height)

    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype=float)

    x1 = np.maximum(gt_boxes[:, None, 0], pred_boxes[None, :, 0])
    y1 = np.maximum(gt_boxes[:, None, 1], pred_boxes[None, :, 1])
    x2 = np.minimum(gt_boxes[:, None, 2], pred_boxes[None, :, 2])
    y2 = np.minimum(gt_boxes[:, None, 3], pred_boxes[None, :, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    gt_area = (
        (gt_boxes[:, 2] - gt_boxes[:, 0])
        * (gt_boxes[:, 3] - gt_boxes[:, 1])
    )
    pred_area = (
        (pred_boxes[:, 2] - pred_boxes[:, 0])
        * (pred_boxes[:, 3] - pred_boxes[:, 1])
    )
    union = gt_area[:, None] + pred_area[None, :] - intersection

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def calculate_ignore_coverage(
    pred_boxes, ignore_boxes, image_width, image_height
):
    """Measure the fraction of each prediction covered by each ignore region."""
    pred_boxes = clamp_boxes(pred_boxes, image_width, image_height)
    ignore_boxes = clamp_boxes(ignore_boxes, image_width, image_height)

    if len(pred_boxes) == 0 or len(ignore_boxes) == 0:
        return np.zeros((len(pred_boxes), len(ignore_boxes)), dtype=float)

    x1 = np.maximum(pred_boxes[:, None, 0], ignore_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], ignore_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], ignore_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], ignore_boxes[None, :, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    pred_area = (
        (pred_boxes[:, 2] - pred_boxes[:, 0])
        * (pred_boxes[:, 3] - pred_boxes[:, 1])
    )

    return np.divide(
        intersection,
        pred_area[:, None],
        out=np.zeros_like(intersection),
        where=pred_area[:, None] > 0,
    )


def get_valid_matches(ious, gt_classes, pred_classes, iou_threshold):
    """Find one-to-one, class-consistent matches using Hungarian assignment."""
    if ious.size == 0:
        return [], []

    class_matches = gt_classes[:, None] == pred_classes[None, :]
    valid_matches = (ious >= iou_threshold) & class_matches

    cost_matrix = np.where(valid_matches, 1.0 - ious, 1e6)
    gt_indices, pred_indices = linear_sum_assignment(cost_matrix)

    matched_pairs = [
        (gt_idx, pred_idx)
        for gt_idx, pred_idx in zip(gt_indices, pred_indices)
        if valid_matches[gt_idx, pred_idx]
    ]
    return (
        [pair[0] for pair in matched_pairs],
        [pair[1] for pair in matched_pairs],
    )


def evaluate_tracking(
    pred_df,
    gt_df,
    ignored_regions,
    selected_classes,
    *,
    total_frames,
    image_width,
    image_height,
    iou_threshold,
    ignore_threshold,
    return_ignored_details=False,
):
    """Evaluate one class set and optionally return details of ignored predictions."""
    accumulator = mm.MOTAccumulator(auto_id=False)

    pred_df = pred_df[pred_df["class"].isin(selected_classes)].copy()
    gt_df = gt_df[gt_df["class"].isin(selected_classes)].copy()

    ignore_xyxy = ignored_regions[
        ["x", "y", "width", "height"]
    ].assign(
        x2=lambda df: df["x"] + df["width"],
        y2=lambda df: df["y"] + df["height"],
    )[["x", "y", "x2", "y2"]].to_numpy()

    ignore_boxes = clamp_boxes(ignore_xyxy, image_width, image_height)

    ignored_count = 0
    ignored_by_region = np.zeros(len(ignore_boxes), dtype=int)
    ignored_details = []

    for frame_id in range(1, total_frames + 1):
        frame_gt = gt_df[gt_df["frame"] == frame_id].copy()
        frame_pred = pred_df[pred_df["frame"] == frame_id].copy()

        gt_boxes = clamp_boxes(
            np.column_stack(
                [
                    frame_gt["x"],
                    frame_gt["y"],
                    frame_gt["x"] + frame_gt["width"],
                    frame_gt["y"] + frame_gt["height"],
                ]
            ),
            image_width,
            image_height,
        )
        pred_boxes = clamp_boxes(
            np.column_stack(
                [
                    frame_pred["x"],
                    frame_pred["y"],
                    frame_pred["x"] + frame_pred["width"],
                    frame_pred["y"] + frame_pred["height"],
                ]
            ),
            image_width,
            image_height,
        )

        gt_classes = frame_gt["class"].to_numpy()
        pred_classes = frame_pred["class"].to_numpy()

        # Match predictions to ground truth first so matched objects are never ignored.
        preliminary_ious = calculate_iou_matrix(
            gt_boxes, pred_boxes, image_width, image_height
        )
        _, matched_pred = get_valid_matches(
            preliminary_ious, gt_classes, pred_classes, iou_threshold
        )
        unmatched_pred = set(range(len(pred_boxes))) - set(matched_pred)

        # Ignore only unmatched predictions whose own area is sufficiently covered.
        ignore_coverage = calculate_ignore_coverage(
            pred_boxes, ignore_boxes, image_width, image_height
        )
        ignored_indices = set()

        for pred_index in unmatched_pred:
            overlapping_regions = np.where(
                ignore_coverage[pred_index] >= ignore_threshold
            )[0]

            if len(overlapping_regions) == 0:
                continue

            ignored_indices.add(pred_index)
            ignored_count += 1
            pred_row = frame_pred.iloc[pred_index]

            for region_index in overlapping_regions:
                ignored_by_region[region_index] += 1
                ignored_details.append(
                    {
                        "frame": frame_id,
                        "track_id": pred_row["id"],
                        "class": pred_row["class"],
                        "confidence": pred_row["confidence"],
                        "x": pred_row["x"],
                        "y": pred_row["y"],
                        "width": pred_row["width"],
                        "height": pred_row["height"],
                        "region_id": ignored_regions.iloc[region_index][
                            "region_id"
                        ],
                        "coverage": ignore_coverage[
                            pred_index, region_index
                        ],
                    }
                )

        # Remove ignored predictions before computing the MOT distance matrix.
        keep_indices = [
            index
            for index in range(len(pred_boxes))
            if index not in ignored_indices
        ]
        pred_boxes = pred_boxes[keep_indices]
        frame_pred = frame_pred.iloc[keep_indices]

        final_ious = calculate_iou_matrix(
            gt_boxes, pred_boxes, image_width, image_height
        )
        gt_classes = frame_gt["class"].to_numpy()
        pred_classes = frame_pred["class"].to_numpy()

        class_matches = gt_classes[:, None] == pred_classes[None, :]
        valid_matches = (final_ious >= iou_threshold) & class_matches

        distances = np.full(final_ious.shape, np.nan, dtype=float)
        distances[valid_matches] = 1.0 - final_ious[valid_matches]

        # Encode class into each identity so car and bus IDs cannot collide.
        gt_ids = [
            int(track_id) * 2 + (1 if cls == "bus" else 0)
            for cls, track_id in zip(frame_gt["class"], frame_gt["id"])
        ]
        pred_ids = [
            int(track_id) * 2 + (1 if cls == "bus" else 0)
            for cls, track_id in zip(frame_pred["class"], frame_pred["id"])
        ]

        accumulator.update(
            gt_ids, pred_ids, distances, frameid=frame_id
        )

    ignore_report = pd.DataFrame(
        {
            "region_id": ignored_regions["region_id"].to_numpy(),
            "ignored_predictions": ignored_by_region,
        }
    )
    ignored_df = pd.DataFrame(ignored_details)

    if return_ignored_details:
        return accumulator, ignored_count, ignore_report, ignored_df
    return accumulator, ignored_count, ignore_report


def get_metrics(accumulator, name):
    """Compute standard MOT metrics from a motmetrics accumulator."""
    metrics = [
        "num_frames",
        "num_objects",
        "num_matches",
        "num_misses",
        "num_false_positives",
        "num_switches",
        "num_fragmentations",
        "mota",
        "motp",
        "idf1",
        "idp",
        "idr",
    ]
    handler = mm.metrics.create()
    return handler.compute(accumulator, metrics=metrics, name=name)


def validate_metric_arithmetic(accumulator):
    """Cross-check MOTA and IDF1 using their component counts."""
    handler = mm.metrics.create()
    metrics = [
        "num_objects",
        "num_matches",
        "num_misses",
        "num_false_positives",
        "num_switches",
        "mota",
        "idf1",
        "idp",
        "idr",
        "idtp",
        "idfp",
        "idfn",
    ]
    results = handler.compute(
        accumulator, metrics=metrics, name="Independent validation"
    )
    row = results.loc["Independent validation"]

    gt_count = int(row["num_objects"])
    fn = int(row["num_misses"])
    fp = int(row["num_false_positives"])
    idsw = int(row["num_switches"])
    manual_mota = 1 - (fn + fp + idsw) / gt_count

    idtp = row["idtp"]
    idfp = row["idfp"]
    idfn = row["idfn"]
    manual_idf1 = 2 * idtp / (2 * idtp + idfp + idfn)

    if not np.isclose(manual_mota, row["mota"], atol=1e-12):
        raise AssertionError("Manual MOTA does not match motmetrics MOTA.")
    if not np.isclose(manual_idf1, row["idf1"], atol=1e-12):
        raise AssertionError("Manual IDF1 does not match motmetrics IDF1.")

    print("\nINDEPENDENT METRIC VALIDATION")
    print(results.to_string())
    print("\nManual MOTA:", manual_mota)
    print("motmetrics MOTA:", row["mota"])
    print("\nManual IDF1:", manual_idf1)
    print("motmetrics IDF1:", row["idf1"])


def validate_reference_results(
    overall_row, ignored_count, total_frames
):
    """Optionally verify the frozen MVI_40172 experiment against known values."""
    assert total_frames == 2635
    assert int(overall_row["num_objects"]) == 17941
    assert int(overall_row["num_matches"]) == 8643
    assert int(overall_row["num_false_positives"]) == 2413
    assert int(overall_row["num_switches"]) == 39
    assert ignored_count == 4836
    assert abs(overall_row["mota"] - 0.347249) < 0.00001
    assert abs(overall_row["idf1"] - 0.451371) < 0.00001
    print("\nAll frozen reference evaluation checks passed.")


def main():
    """Load the CSV inputs, run overall/class-wise evaluation, and save reports."""
    args = parse_args()
    if not 0 < args.iou_threshold <= 1:
        raise ValueError("--iou-threshold must be in the interval (0, 1].")
    if not 0 <= args.ignore_threshold <= 1:
        raise ValueError("--ignore-threshold must be in the interval [0, 1].")

    predictions = pd.read_csv(args.predictions)
    ground_truth = pd.read_csv(args.ground_truth)
    ignored_regions = pd.read_csv(args.ignored_regions)

    validate_columns(
        predictions,
        ["frame", "id", "class", "confidence", "x", "y", "width", "height"],
        "Predictions",
    )
    validate_columns(
        ground_truth,
        ["frame", "id", "class", "x", "y", "width", "height"],
        "Ground truth",
    )
    validate_columns(
        ignored_regions,
        ["region_id", "x", "y", "width", "height"],
        "Ignored regions",
    )

    print("Final Evaluation Configuration")
    print("IoU threshold:", args.iou_threshold)
    print("Ignore threshold:", args.ignore_threshold)
    print("Classes:", args.classes)
    print("Total frames:", args.total_frames)

    overall_accumulator, ignored_count, ignore_report, ignored_predictions = (
        evaluate_tracking(
            predictions,
            ground_truth,
            ignored_regions,
            args.classes,
            total_frames=args.total_frames,
            image_width=args.image_width,
            image_height=args.image_height,
            iou_threshold=args.iou_threshold,
            ignore_threshold=args.ignore_threshold,
            return_ignored_details=True,
        )
    )

    overall_metrics = get_metrics(overall_accumulator, "Overall")
    validate_metric_arithmetic(overall_accumulator)

    class_metric_tables = []
    for class_name in args.classes:
        class_accumulator, _, _ = evaluate_tracking(
            predictions,
            ground_truth,
            ignored_regions,
            [class_name],
            total_frames=args.total_frames,
            image_width=args.image_width,
            image_height=args.image_height,
            iou_threshold=args.iou_threshold,
            ignore_threshold=args.ignore_threshold,
        )
        class_metric_tables.append(get_metrics(class_accumulator, class_name))

    all_metrics = pd.concat([overall_metrics, *class_metric_tables])

    print("\nOVERALL AND CLASS-WISE TRACKING RESULTS")
    print(all_metrics.round(6).to_string())
    print("\nTotal ignored predictions:", ignored_count)
    print("\nIgnored predictions by region:")
    print(ignore_report.to_string(index=False))

    if args.validate_reference:
        validate_reference_results(
            overall_metrics.loc["Overall"], ignored_count, args.total_frames
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(args.output_dir / "final_metrics.csv")
    ignore_report.to_csv(
        args.output_dir / "ignore_region_report.csv", index=False
    )
    ignored_predictions.to_csv(
        args.output_dir / "ignored_predictions.csv", index=False
    )

    print("\nEvaluation files saved to:", args.output_dir.resolve())


if __name__ == "__main__":
    main()