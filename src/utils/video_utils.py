# Handle video reading, metadata extraction, and annotated video writing.

import cv2
import os


class VideoProcessor:

    def __init__(self, input_path, output_path):

        self.input_path = input_path
        self.output_path = output_path

        self.cap = cv2.VideoCapture(input_path)

        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.total_frames = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if self.fps <= 0 or self.width <= 0 or self.height <= 0:
            self.cap.release()
            raise ValueError("Invalid video metadata.")

        output_dir = os.path.dirname(self.output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            self.fps,
            (self.width, self.height)
        )

        if not self.writer.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Cannot create output video: {self.output_path}"
            )

        print(f"Video loaded: {input_path}")
        print(f"Resolution: {self.width}x{self.height}")
        print(f"FPS: {self.fps}")
        print(f"Total frames: {self.total_frames}")

    def read_frames(self):

        ret, frame = self.cap.read()

        if not ret:
            return None

        return frame

    def write_frame(self, frame):

        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                "Frame dimensions do not match the output video dimensions."
            )

        self.writer.write(frame)

    def release(self):

        self.cap.release()
        self.writer.release()

        print("Video resources released.")