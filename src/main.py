# Run YOLO11 object detection and ByteTrack tracking, then save annotated video and predictions to Google Drive.

import cv2
import pandas as pd

from pathlib import Path

from src.detection.detector import ObjectDetector
from src.tracking.tracker import ObjectTracker
from src.utils.video_utils import VideoProcessor


def main():

    # Define input and output paths
    # Set the correct Google Drive path for the UA-DETRAC input video.

    input_video = "/content/drive/MyDrive/UA_DETRAC/MVI_40172.mp4"
    output_video = "data/outputs/tracking_output.mp4"
    predictions_path = Path(
        "/content/drive/MyDrive/UA_DETRAC/MVI_40172/tracking_predictions.csv"
    )

    # Ensure output directory exists
    Path("data/outputs").mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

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
        input_path=input_video,
        output_path=output_video
    )

    frame_count = 0
    prediction_records = []

    try:

        while True:

            frame = video.read_frames()

            if frame is None:
                break

            frame_count += 1

            # Track objects in the current frame
            tracked_objects = tracker.track(frame)

            # Store tracking predictions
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

                label = (
                    f"ID: {obj['track_id']} | "
                    f"{obj['class_name']} | "
                    f"{obj['confidence']:.2f}"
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

            # Write annotated frame
            video.write_frame(frame)

            if frame_count % 50 == 0:
                print(f"Processed frames: {frame_count}")

    finally:
        video.release()

    # Export tracking predictions to Google Drive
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

    predictions_df.to_csv(predictions_path, index=False)

    print("\nTracking completed.")
    print(f"Total frames: {frame_count}")
    print(f"Total predictions: {len(predictions_df)}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()