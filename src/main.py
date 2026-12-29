# Run YOLO11 object detection and ByteTrack tracking using centralized YAML configuration.

import cv2
import yaml
import pandas as pd

from pathlib import Path

from src.detection.detector import ObjectDetector
from src.tracking.tracker import ObjectTracker
from src.utils.video_utils import VideoProcessor


def main():

    # Load project configuration.

    config_path = Path("configs/config.yaml")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Read model configuration.

    model_config = config["model"]

    model_path = model_config["weights"]
    confidence_threshold = model_config["confidence_threshold"]
    iou_threshold = model_config["iou_threshold"]

    classes = config["classes"]

    # Read tracking configuration.

    tracker_config = config["tracking"]["tracker_config"]

    # Read video paths.

    input_video = config["video"]["input_path"]
    output_video = Path(config["video"]["output_path"])
    predictions_path = Path(config["video"]["predictions_path"])

    # Create output directories.

    output_video.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize object detector.

    detector = ObjectDetector(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        classes=classes
    )

    # Initialize object tracker.

    tracker = ObjectTracker(
        model=detector.model,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        classes=classes,
        tracker_config=tracker_config,
        device=detector.device
    )

    # Initialize video processor.

    video = VideoProcessor(
        input_path=input_video,
        output_path=str(output_video)
    )

    frame_count = 0
    prediction_records = []

    # Define the final cyan visualization style.
    box_color = (255, 255, 0)  # Cyan in OpenCV BGR format.
    font_color = (255, 255, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    box_thickness = 1
    font_scale = 0.45
    font_thickness = 1

    try:

        while True:

            frame = video.read_frames()

            if frame is None:
                break

            frame_count += 1

            # Track objects in the current frame.

            tracked_objects = tracker.track(frame)

            # Store tracking predictions.

            for obj in tracked_objects:

                x1, y1, x2, y2 = obj["bbox"]

                prediction_records.append({
                    "frame": frame_count,
                    "id": obj["track_id"],
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "confidence": obj["confidence"],
                    "class": obj["class_name"]
                })

            # Draw bounding boxes and tracking IDs.

            # Draw tracking bounding boxes and labels using the final cyan style.

            for obj in tracked_objects:

                x1, y1, x2, y2 = map(int, obj["bbox"])

                label = (
                    f"ID: {obj['track_id']} | "
                    f"{obj['class_name']} | "
                    f"{obj['confidence']:.2f}"
                )

                # Draw a thin cyan bounding box.
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    box_thickness,
                    cv2.LINE_AA
                )

                # Draw a small cyan tracking label.
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 7, 18)),
                    font,
                    font_scale,
                    font_color,
                    font_thickness,
                    cv2.LINE_AA
                )

            # Write annotated frame.

            video.write_frame(frame)

            if frame_count % 50 == 0:
                print(f"Processed frames: {frame_count}")

    finally:

        video.release()

    # Export tracking predictions.

    predictions_df = pd.DataFrame(
        prediction_records,
        columns=[
            "frame",
            "id",
            "x",
            "y",
            "width",
            "height",
            "confidence",
            "class"
        ]
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nTracking completed.")
    print(f"Total frames: {frame_count}")
    print(f"Total predictions: {len(predictions_df)}")
    print(f"Output video: {output_video}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()


