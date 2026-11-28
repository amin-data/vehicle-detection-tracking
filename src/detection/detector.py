from cycler import V

import torch 
import numpy as np 

from ultralytics import YOLO

class ObjectDetector:

    def __init__(
            self, 
            model_path='yolo11n.pt', 
            confidence_threshold=0.25,
            iou_threshold=0.45, 
            classes=None
    ):
        self.model_path = model_path 
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes 


        self.device = '0' if torch.cuda.is_available() else 'cpu'

        self.model = YOLO(self.model_path)

        print(f"YOLO model loaded: {self.model_path}")
        print(f"Running on: {self.device}")

    def detect(self, image):
        if image is None: 
            raise ValueError(f"Input image is empty or invalid.")

        results = self.model.predict(
            source = image, 
            conf = self.confidence_threshold, 
            iou = self.iou_threshold, 
            classes = self.classes, 
            device = self.device, 
            verbose = False 
        )

        detections = []

        for result in results:
            boxes = result.boxes 

            if boxes is None:
                continue

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                confidence = float(box.conf[0].cpu().item())

                class_id = int(box.cls[0].cpu().item())

                class_name = self.model.names[class_id]

                detection = {
                    'bbox': [
                        float(x1), 
                        float(y1), 
                        float(x2), 
                        float(y2)
                    ], 
                    'confidence': confidence, 
                    'class_id': class_id, 
                    'class_name': class_name
                }

                detections.append(detection)

            return detections 








