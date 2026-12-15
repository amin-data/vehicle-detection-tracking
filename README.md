# Vehicle Detection and Multi-Object Tracking

A computer vision project for detecting and tracking vehicles and pedestrians in traffic videos using YOLO11 and ByteTrack.

## Overview

This project implements an end-to-end object detection and multi-object tracking pipeline for traffic surveillance videos.

It combines YOLO11 for object detection, ByteTrack for maintaining object identities across consecutive frames, and OpenCV for video processing.

The pipeline processes traffic videos frame by frame, detects relevant objects, assigns persistent tracking IDs, and generates annotated output videos and structured tracking predictions.

## Features

- Object detection using pretrained YOLO11n.
- Multi-object tracking using ByteTrack.
- Persistent object IDs across video frames.
- Bounding box and confidence visualization.
- Video processing with OpenCV.
- Export of tracking predictions to CSV.
- Quantitative tracking evaluation using MOTA, IDF1, ID Precision, and ID Recall.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Ultralytics YOLO11 | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and visualization |
| NumPy | Numerical operations |
| Pandas | Prediction data management |
| Matplotlib | Visualization |

## Project Architecture

```text
vehicle-detection-tracking/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── videos/
│   └── outputs/
│
├── notebooks/
│
├── src/
│   ├── detection/
│   │   └── detector.py
│   │
│   ├── tracking/
│   │   └── tracker.py
│   │
│   ├── utils/
│   │   └── video_utils.py
│   │
│   └── main.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Main Components

**1. Object Detection — `detector.py`**

Implements the `ObjectDetector` class using YOLO11n.

For each detected object, the detector extracts:
- Bounding box coordinates.
- Confidence score.
- Class ID.
- Class name.

**2. Object Tracking — `tracker.py`**

Implements the `ObjectTracker` class using ByteTrack.

The tracker maintains object identities across consecutive frames using persistent tracking state.

**3. Video Processing — `video_utils.py`**

Handles:
- Video input and frame extraction.
- Video properties such as FPS and resolution.
- Output video generation.
- Resource management.

**4. Main Pipeline — `main.py`**

Integrates detection, tracking, and video processing into a complete pipeline.

It also collects tracking predictions and exports them into a CSV file.

## Dataset

The tracking evaluation was performed using the **UA-DETRAC dataset**.

The selected sequence was:

`MVI_40172`

Dataset characteristics:

| Property | Value |
|---|---:|
| Sequence | MVI_40172 |
| Number of frames | 2,635 |
| Resolution | 960 × 540 |
| Video FPS | 25 |
| Ground Truth annotations | 18,142 |
| Evaluated classes | Car, Bus |

The original sequence images and annotations were used to construct the evaluation video and Ground Truth data.

The dataset itself is not included in this repository.

### Ground Truth Preparation

The original vehicle categories were mapped as follows:

| Original category | Evaluation category |
|---|---|
| Car | Car |
| Van | Car |
| Bus | Bus |
| Others | Excluded |

Van annotations were mapped to the car category because the COCO-pretrained YOLO model does not provide a separate van class.

The `others` category was excluded from this evaluation.

After preprocessing, the evaluation Ground Truth contained 17,941 annotations.

## Installation

### 1. Clone the repository

```bash
# Clone the project repository.
git clone https://github.com/amin-data/vehicle-detection-tracking.git

# Navigate into the project directory.
cd vehicle-detection-tracking
```

### 2. Install dependencies

```bash
# Install the project dependencies.
pip install -r requirements.txt
```

PyTorch should be installed separately according to the available hardware and CUDA configuration.

### 3. Prepare the input video

Place the input traffic video in the appropriate directory or configure its path in `main.py`.

### 4. Run the pipeline

```bash
# Run the complete detection and tracking pipeline.
python -m src.main
```

The pipeline uses the pretrained YOLO11n weights and generates an annotated tracking video and prediction CSV.

## Configuration

The detection configuration is defined in `configs/config.yaml`.

Example:

```yaml
# Configure the detection model, target classes, and video paths.

model:
  name: yolo11n
  weights: yolo11n.pt
  confidence_threshold: 0.25
  iou_threshold: 0.45

classes:
  - 0
  - 2
  - 3
  - 5
  - 7

video:
  input_path: data/videos/traffic.mp4
  output_path: data/outputs/detection_output.mp4
```

COCO class IDs used:

| Class ID | Category |
|---:|---|
| 0 | Person |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

## Tracking Evaluation

The tracking pipeline was evaluated against the Ground Truth annotations of sequence MVI_40172.

### Evaluation Configuration

| Parameter | Value |
|---|---:|
| IoU matching threshold | 0.50 |
| Ignore Region overlap threshold | 0.50 |
| Evaluated classes | Car, Bus |
| Number of frames | 2,635 |

Predictions matching the Ground Truth were evaluated using class-aware, one-to-one matching.

Unmatched predictions with at least 50% of their bounding box area inside a dataset Ignore Region were excluded from the evaluation.

This Ignore Region handling represents the custom evaluation policy implemented in this project.

### Evaluation Results

| Metric | Result |
|---|---:|
| MOTA | 34.72% |
| MOTP | 0.1539 |
| IDF1 | 45.14% |
| ID Precision | 59.06% |
| ID Recall | 36.53% |
| ID Switches | 39 |
| Fragmentations | 123 |
| False Positives | 2,413 |
| False Negatives | 9,259 |

A total of 4,836 unmatched predictions were excluded through the Ignore Region policy.

**Evaluation note:** These results represent a custom single-sequence MOT evaluation using CLEAR MOT-style metrics. They should not be interpreted as results from the complete official UA-DETRAC PR-based evaluation protocol.

### Ignore Region Sensitivity Analysis

The effect of different Ignore Region overlap thresholds was investigated while keeping the remaining evaluation settings unchanged.

| Ignore Threshold | MOTA | IDF1 | False Positives |
|---|---:|---:|---:|
| No Ignore | 7.77% | 38.69% | 7,249 |
| 0.30 | 40.61% | 46.84% | 1,358 |
| 0.50 | 34.72% | 45.14% | 2,413 |
| 0.70 | 27.48% | 43.20% | 3,713 |

An overlap threshold of 0.50 was selected as the primary evaluation setting to avoid overly aggressive exclusion of predictions.

## Output

The pipeline generates:

**1. Annotated Video**

An output video containing:
- Detected object bounding boxes.
- Tracking IDs.
- Object classes.
- Detection confidence scores.

**2. Tracking Predictions CSV**

The structured prediction file contains:

| Column | Description |
|---|---|
| frame | Frame number |
| id | Tracking ID |
| x | Bounding box top-left x coordinate |
| y | Bounding box top-left y coordinate |
| width | Bounding box width |
| height | Bounding box height |
| confidence | Detection confidence |
| class | Predicted object category |

## Limitations

- The evaluation uses a single UA-DETRAC sequence.
- The detector uses pretrained YOLO11n weights without dataset-specific fine-tuning.
- Evaluation is restricted to car and bus categories.
- Van annotations are mapped to the car category.
- Ignore Region handling uses a custom overlap threshold.
- The evaluation does not implement the complete official UA-DETRAC PR-based benchmark protocol.
- Tracking performance may vary with traffic density, occlusion, lighting, and camera conditions.

## Future Improvements

- Evaluate on additional UA-DETRAC sequences.
- Add more comprehensive detection metrics such as Precision, Recall, and mAP.
- Investigate tracking performance using HOTA.
- Optimize inference speed and tracking latency.
- Explore improved detection models and tracking configurations.
- Extend the pipeline to additional traffic object categories.

## Author

**Amin**

GitHub: [amin-data](https://github.com/amin-data)