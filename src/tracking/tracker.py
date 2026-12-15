# Track detected objects across video frames using YOLO and ByteTrack.

class ObjectTracker:

    def __init__(
        self,
        model,
        confidence_threshold=0.25,
        iou_threshold=0.45,
        classes=None,
        tracker_config="bytetrack.yaml",
        device="0"
    ):

        self.model = model
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes
        self.tracker_config = tracker_config
        self.device = device

        print(f"Tracker initialized: {tracker_config}")

    def track(self, frame):

        if frame is None:
            raise ValueError("Input frame is empty or invalid.")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=self.classes,
            device=self.device,
            verbose=False
        )

        tracked_objects = []

        for result in results:

            boxes = result.boxes

            if boxes is None or boxes.id is None:
                continue

            for box in boxes:

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                track_id = int(box.id[0].cpu().item())
                confidence = float(box.conf[0].cpu().item())
                class_id = int(box.cls[0].cpu().item())

                class_name = self.model.names[class_id]

                tracked_object = {
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "track_id": track_id,
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name
                }

                tracked_objects.append(tracked_object)

        return tracked_objects