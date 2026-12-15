# Vehicle Detection and Multi-Object Tracking

A computer vision project for detecting and tracking vehicles and pedestrians in traffic videos using YOLO11 and ByteTrack.

## Overview

This project implements an end-to-end object detection and multi-object tracking pipeline for traffic surveillance videos.

It combines YOLO11 for object detection, ByteTrack for maintaining object identities across consecutive frames, and OpenCV for video processing.

The pipeline processes traffic videos frame by frame, detects relevant objects, assigns persistent tracking IDs, and generates annotated output videos and structured tracking predictions.

The project also includes a quantitative evaluation of tracking performance using Ground Truth annotations from the UA-DETRAC dataset.

## Features

- Object detection using pretrained YOLO11n.
- Multi-object tracking using ByteTrack.
- Persistent object IDs across video frames.
- Bounding box and confidence visualization.
- Video processing with OpenCV.
- Configurable detection and tracking parameters using YAML.
- Export of tracking predictions to CSV.
- Quantitative tracking evaluation using MOTA, MOTP, IDF1, ID Precision, and ID Recall.
- Ignore Region handling during evaluation.
- Ignore Region sensitivity analysis.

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
| PyYAML | Configuration management |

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

The detector supports configurable confidence thresholds, IoU thresholds, and class filtering.

**2. Object Tracking — `tracker.py`**

Implements the `ObjectTracker` class using ByteTrack.

The tracker maintains object identities across consecutive frames using persistent tracking state.

The YOLO model performs detection, while ByteTrack associates detections across frames to maintain object identities.

**3. Video Processing — `video_utils.py`**

Handles:

- Video input and frame extraction.
- Video properties such as FPS and resolution.
- Annotated output video generation.
- Video resource management.

**4. Main Pipeline — `main.py`**

Integrates detection, tracking, and video processing into a complete pipeline.

It also collects tracking predictions and exports them into a structured CSV file.

Detection, tracking, and video parameters are loaded from `configs/config.yaml`.

## Dataset

The tracking evaluation was performed using the **UA-DETRAC dataset**.

The selected sequence was:

`MVI_40172`

### Dataset Characteristics

| Property | Value |
|---|---:|
| Sequence | MVI_40172 |
| Number of frames | 2,635 |
| Resolution | 960 × 540 |
| Generated evaluation video FPS | 25 |
| Original Ground Truth annotations | 18,142 |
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

After preprocessing, the evaluation Ground Truth contained **17,941 annotations**.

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

For GPU acceleration, install a PyTorch version compatible with your CUDA environment.

### 3. Prepare the input video

Place your input traffic video inside:

`data/videos/`

Alternatively, update the input video path in:

`configs/config.yaml`

### 4. Run the pipeline

```bash
# Run the complete detection and tracking pipeline.
python -m src.main
```

The pipeline automatically loads the YOLO11n weights if they are not already available.

It generates:

- An annotated tracking video.
- A CSV file containing tracking predictions.

## Configuration

All main pipeline settings are defined in `configs/config.yaml`.

Example:

```yaml
# Central configuration for object detection, tracking, and video processing.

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

tracking:
  tracker_config: bytetrack.yaml

video:
  input_path: data/videos/MVI_40172.mp4
  output_path: data/outputs/tracking_output.mp4
  predictions_path: data/outputs/tracking_predictions.csv
```

### COCO Class IDs

The pretrained YOLO11 model uses the following COCO class IDs:

| Class ID | Category |
|---:|---|
| 0 | Person |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

The target classes can be modified directly in the configuration file.

## Tracking Evaluation

The tracking pipeline was evaluated against the Ground Truth annotations of UA-DETRAC sequence `MVI_40172`.

### Evaluation Configuration

| Parameter | Value |
|---|---:|
| IoU matching threshold | 0.50 |
| Ignore Region overlap threshold | 0.50 |
| Evaluated classes | Car, Bus |
| Number of frames | 2,635 |

Predictions and Ground Truth annotations were matched using class-aware, one-to-one assignment with an IoU threshold of 0.50.

Unmatched predictions with at least 50% of their bounding box area inside a dataset Ignore Region were excluded from the evaluation.

This Ignore Region handling represents the custom evaluation policy implemented for this project and should not be interpreted as the official UA-DETRAC evaluation procedure.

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

**MOTP interpretation:** In this implementation, MOTP represents the average matching distance based on `1 - IoU`. Therefore, lower values indicate better localization accuracy.

A total of 4,836 unmatched predictions were excluded through the Ignore Region policy.

**Evaluation note:** These results represent a custom single-sequence MOT evaluation using CLEAR MOT-style metrics and identity-based evaluation. They should not be interpreted as results from the complete official UA-DETRAC PR-based evaluation protocol.

### Ignore Region Sensitivity Analysis

The effect of different Ignore Region overlap thresholds was investigated while keeping the remaining evaluation settings unchanged.

| Ignore Threshold | MOTA | IDF1 | False Positives |
|---|---:|---:|---:|
| No Ignore | 7.77% | 38.69% | 7,249 |
| 0.30 | 40.61% | 46.84% | 1,358 |
| 0.50 | 34.72% | 45.14% | 2,413 |
| 0.70 | 27.48% | 43.20% | 3,713 |

An overlap threshold of 0.50 was selected as the primary evaluation setting to avoid overly aggressive exclusion of predictions.

The sensitivity analysis demonstrates that Ignore Region handling has a substantial effect on false positives and the resulting tracking metrics.

## Output

The pipeline generates two main outputs.

### 1. Annotated Video

An output video containing:

- Detected object bounding boxes.
- Tracking IDs.
- Object classes.
- Detection confidence scores.

Default output path:

`data/outputs/tracking_output.mp4`

### 2. Tracking Predictions CSV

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

Default output path:

`data/outputs/tracking_predictions.csv`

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
- Evaluate performance under different traffic and environmental conditions.

## Author

**Amin Beigli**

GitHub: [amin-data](https://github.com/amin-data)