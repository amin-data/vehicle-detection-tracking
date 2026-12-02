import cv2 


class VideoProcessor:

    def __init__(self, input_path, output_path):

        self.input_path = input_path
        self.output_path = output_path

        self.cap = cv2.VideoCapture(input_path)

        if not self.cap.isOpened():
            raise ValueError(f'Cannot open video {input_path}')

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.heights = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            output_path, 
            fourcc,
            self.fps, 
            (self.width, self.heights)
        )

        print(f'Video loaded: {input_path}')
        print(f'Resolution: {self.width}x{self.heights}')
        print(f'FPS: {self.fps}')
        print(f'Total frames: {self.total_frames}')

    def read_frames(self):
        ret, frame = self.cap.read()

        if not ret:
            return None

        return frame  

    def write_frame(self, frame):
        self.writer.write(frame)

    def release(self):
        self.cap.release()
        self.writer.release()

        print('Video resource released')










