from src.detection.detector import ObjectDetector
from src.utils.video_utils import VideoProcessor 
import cv2 


def main():

    #Initialize object detector 
    detector = ObjectDetector(
        model_path = "yolo11n.pt", 
        confidence_threshold = 0.25, 
        iou_threshold = 0.45, 
        classes = [0, 2, 3, 5, 7]
    )


    #Initialize video processor 

    video = VideoProcessor(
        input_path="data/videos/traffic.mp4",
        output_path="data/outputs/detection_output.mp4"
    )

    frame_count = 0 

    try:
        while True: 

            frame = video.read_frames()

            if frame is None: 
                break 

            detections = detector.detect(frame)

            for detection in detections: 

                x1, y1, x2, y2 = map(int, detection['bbox'])

                label = (
                    f'{detection['class_name']}: ' 
                    f'{detection['confidence']:.2f}'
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
                    (x1, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, 
                    (0, 255, 0), 
                    2
                )


            video.write_frame(frame) 

            frame_count += 1 

            if frame_count %50 == 0:
                print(f'processed frames: {frame_count}')

    finally: 
        video.release()

    print(f'processing cmpleted. Total frames: {frame_count}')


if __name__ == '__main__':
    main()








