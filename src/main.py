# Run YOLO object detection and ByteTrack tracking, then export annotated video and tracking predictions.

import cv2
import pandas as pd

from pathlib import Path

from src.detection.detector import ObjectDetector
from src.tracking.tracker import ObjectTracker
from src.utils.video_utils import VideoProcessor


def main():

    # Initialize object detector
    detector = ObjectDetector(
        model_path="yolo11n.pt",
        confidence_threshold=0.25,
        iou_threshold=0.45,
        classes=[0, 2, 3, 5, 7]
    )

    # Initialize object tracker
    tracker = ObjectTracker(
        model=detector.model,
        confidence_threshold=0.25,
        iou_threshold=0.45,
        classes=[0, 2, 3, 5, 7],
        tracker_config="bytetrack.yaml",
        device=detector.device
    )

    # Initialize video processor
    video = VideoProcessor(
        input_path="data/videos/traffic.mp4",
        output_path="data/outputs/tracking_output.mp4"
    )

    frame_count = 0

    # Store all tracked-object predictions across video frames
    prediction_records = []

    try:

        while True:

            frame = video.read_frame()

            if frame is None:
                break

            # Update frame counter
            frame_count += 1

            # Track objects in the current frame
            tracked_objects = tracker.track(frame)

            # Save tracking predictions for evaluation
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

            # Draw bounding boxes and tracking IDs
            for obj in tracked_objects:

                x1, y1, x2, y2 = map(int, obj["bbox"])

                track_id = obj["track_id"]
                class_name = obj["class_name"]
                confidence = obj["confidence"]

                label = (
                    f"ID: {track_id} | "
                    f"{class_name} | "
                    f"{confidence:.2f}"
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Write annotated frame to output video
            video.write_frame(frame)

            if frame_count % 50 == 0:
                print(f"Processed frames: {frame_count}")

    finally:

        video.release()

    # Export tracking predictions to CSV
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

    predictions_path = Path("data/outputs/tracking_predictions.csv")

    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    predictions_df.to_csv(predictions_path, index=False)

    print("\nTracking completed.")
    print(f"Total frames: {frame_count}")
    print(f"Total predictions: {len(predictions_df)}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
