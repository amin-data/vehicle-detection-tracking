# Vehicle Detection and Multi-Object Tracking

<p align="center">
  <img src="assets/demo.gif" alt="Vehicle Detection and Multi-Object Tracking Demo" width="900">
</p>

A modular computer vision pipeline for detecting and tracking vehicles and pedestrians in traffic videos using YOLO11 and BoT-SORT.

The project focuses on multi-object tracking, identity consistency, and tracking robustness under challenging conditions such as partial and full occlusion.

## Overview

This project implements an end-to-end vehicle and pedestrian detection and multi-object tracking pipeline.

It combines:

- **YOLO11n** for object detection.
- **BoT-SORT** for multi-object tracking.
- **OpenCV** for video processing and visualization.
- **Python and Pandas** for structured prediction export.
- **A custom evaluation pipeline** for quantitative MOT assessment.

The final configuration uses BoT-SORT without appearance-based Re-Identification (ReID). This configuration achieved the strongest overall tracking performance among the evaluated experiments.

## Features

- Vehicle and pedestrian detection using pretrained YOLO11n.
- Multi-object tracking using configurable ByteTrack and BoT-SORT configurations.
- Persistent tracking IDs across video frames.
- Configurable detection thresholds and object classes.
- Customizable tracker configurations using YAML.
- Cyan bounding-box and tracking-ID visualization.
- Export of tracking predictions to CSV.
- Quantitative evaluation using MOTA, MOTP, IDF1, ID Precision, and ID Recall.
- ID Switch and Track Fragmentation analysis.
- Custom Ignore Region handling during evaluation.
- Comparative experiments with and without appearance-based ReID.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Ultralytics YOLO11 | Object detection |
| ByteTrack | Multi-object tracking baseline |
| BoT-SORT | Final tracking algorithm |
| OpenCV | Video processing and visualization |
| NumPy | Numerical operations |
| Pandas | Prediction data management |
| PyYAML | Configuration management |
| motmetrics | Tracking evaluation |
| SciPy | Assignment and optimization |

## Project Architecture

```text
vehicle-detection-tracking/
│
├── assets/
│   └── demo.gif
│
├── configs/
│   ├── config.yaml
│   └── trackers/
│       ├── bytetrack.yaml
│       ├── bytetrack_buffer60.yaml
│       ├── botsort_buffer60.yaml
│       └── botsort_reid_buffer60.yaml
│
├── src/
│   ├── detection/
│   │   └── detector.py
│   ├── tracking/
│   │   └── tracker.py
│   ├── evaluation/
│   │   └── evaluate.py
│   ├── utils/
│   │   └── video_utils.py
│   └── main.py
│
├── data/
│   ├── videos/
│   ├── annotations/
│   └── outputs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

The `data/` directory is intended for local datasets, annotations, and generated outputs. Large datasets, videos, and generated artifacts are excluded from Git.

### Main Components

**Object Detection — `detector.py`**

Initializes the pretrained YOLO11n model and provides configurable detection functionality.

**Object Tracking — `tracker.py`**

Integrates YOLO detections with the selected Ultralytics tracking algorithm. Tracking state is maintained across consecutive frames.

**Video Processing — `video_utils.py`**

Handles video input, frame extraction, video metadata, annotated output generation, and resource management.

**Tracking Evaluation — `evaluate.py`**

Evaluates tracking predictions against Ground Truth annotations using class-aware matching, Ignore Region handling, and identity-based tracking metrics.

**Main Pipeline — `main.py`**

Integrates model initialization, tracking, video processing, visualization, and prediction export.

## Dataset

Experiments were conducted using one selected sequence from the UA-DETRAC dataset.

### Dataset Characteristics

| Property | Value |
|---|---|
| Dataset | UA-DETRAC |
| Sequence | MVI_40172 |
| Number of frames | 2,635 |
| Resolution | 960 × 540 |
| Processed video FPS | 25 |
| Original Ground Truth annotations | 18,142 |
| Evaluation annotations | 17,941 |
| Evaluated classes | Car, Bus |

The dataset and original annotation files are not included in this repository.

### Ground Truth Preparation

The original UA-DETRAC categories were mapped as follows:

| Original category | Evaluation category |
|---|---|
| Car | Car |
| Van | Car |
| Bus | Bus |
| Others | Excluded |

Van annotations were mapped to the Car category because the pretrained COCO model does not provide a separate Van class.

The final evaluation Ground Truth contains 17,941 annotations:
- 17,315 Car annotations.
- 626 Bus annotations.

### Detection Classes

The YOLO11n detector processes the following COCO classes:

| COCO Class ID | Category |
|---:|---|
| 0 | Person |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

Although all five categories are detected and tracked, quantitative evaluation in this project is restricted to Car and Bus because the prepared evaluation Ground Truth covers those categories.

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
# Install the pinned project dependencies.
pip install -r requirements.txt
```

PyTorch should be installed separately according to the available hardware and CUDA configuration.

### 3. Prepare the input video

Place the input traffic video inside:

`data/videos/`

Alternatively, update the video path in:

`configs/config.yaml`

### 4. Run the pipeline

```bash
# Run the complete detection and tracking pipeline.
python -m src.main
```

The pipeline generates:

- An annotated tracking video.
- A CSV file containing tracking predictions.

The YOLO11n weights are loaded automatically by Ultralytics if they are not already available.

## Final Configuration

The final selected configuration uses:

| Parameter | Value |
|---|---|
| Detector | YOLO11n |
| Tracker | BoT-SORT |
| ReID | Disabled |
| Ultralytics | 8.4.265 |
| Detection confidence | 0.10 |
| Detection NMS IoU | 0.45 |
| Track buffer | 60 |
| Track high threshold | 0.25 |
| Track low threshold | 0.10 |
| New track threshold | 0.25 |
| Association threshold | 0.80 |
| Global motion compensation | None |

The tracker configuration is stored in:

`configs/trackers/botsort_buffer60.yaml`

Detection classes and video paths are configured in:

`configs/config.yaml`

### Visualization

The final annotated output uses:

- Cyan bounding boxes (`#00FFFF`).
- 1-pixel bounding-box thickness.
- Cyan tracking labels.
- Font scale of 0.45.
- Anti-aliased lines and text.

## Tracking Experiments

Three controlled experiments were conducted using the same detector, video sequence, Ultralytics version, detection confidence, and track buffer.

### Experiment Design

| Experiment | Tracker | Confidence | Buffer | ReID |
|---|---|---:|---:|---|
| A | ByteTrack | 0.10 | 60 | Disabled |
| B | BoT-SORT | 0.10 | 60 | Disabled |
| C | BoT-SORT | 0.10 | 60 | Enabled |

For both BoT-SORT experiments, global motion compensation was disabled because the selected sequence uses a fixed camera.

The ReID experiment used YOLO-based appearance features (`model: auto`) with `proximity_thresh=0.0`.

### Quantitative Results

All experiments were evaluated using the same custom evaluation protocol.

| Metric | ByteTrack | BoT-SORT | BoT-SORT + ReID |
|---|---:|---:|---:|
| MOTA | 33.87% | **36.82%** | 15.45% |
| MOTP | 0.1557 | **0.1158** | 0.1494 |
| IDF1 | 44.88% | **50.46%** | 21.52% |
| ID Precision | 57.63% | **64.26%** | 26.72% |
| ID Recall | 36.74% | **41.54%** | 18.01% |
| ID Switches | 46 | **18** | 804 |
| Fragmentations | 106 | **55** | 626 |
| False Positives | 2,658 | **2,488** | 4,261 |
| False Negatives | 9,161 | **8,830** | 10,105 |

Lower MOTP values indicate better localization accuracy in this implementation because MOTP represents the average matching distance based on `1 - IoU`.

### Experiment Analysis

**ByteTrack**

ByteTrack provides a lightweight motion-based tracking baseline. Increasing its track buffer from 30 to 60 did not resolve the selected long-term occlusion case.

**BoT-SORT without ReID**

BoT-SORT achieved the strongest overall results among the evaluated configurations.

Compared with ByteTrack, it achieved:

- Higher MOTA and IDF1.
- Fewer ID switches.
- Fewer track fragmentations.
- Fewer false positives and false negatives.

This configuration was selected for the final project.

**BoT-SORT with ReID**

Appearance-based ReID was enabled using YOLO-extracted features.

The experiment used unrestricted proximity gating (`proximity_thresh=0.0`) to investigate whether appearance information could recover identities after large spatial displacement.

However, this configuration produced substantially more ID switches and fragmentations and a considerable reduction in MOTA and IDF1.

It was therefore not selected for the final pipeline.

These results describe the tested configurations on the selected sequence and should not be interpreted as a general ranking of the tracking algorithms.

## Identity Recovery and Occlusion Analysis

A specific case study investigated a red vehicle that becomes heavily occluded by a passing bus.

The vehicle is initially detected and tracked, becomes fully occluded, and subsequently reappears.

### Observed Failure Mechanism

Diagnostic instrumentation of ByteTrack revealed the following sequence:

1. Partial occlusion caused the vehicle's detected bounding box to shrink and shift.
2. The resulting observations affected the motion state estimated by the Kalman filter.
3. During full occlusion, the predicted bounding box drifted away from the vehicle's actual reappearance location.
4. The resulting spatial association cost became too high for successful matching.
5. The previous track was eventually removed, and the reappearing vehicle received a new tracking ID.

In the diagnostic run with `track_buffer=60`, the previous track remained available during the occlusion period but its predicted position drifted substantially away from the new detection.

The diagnostic association cost reached 1.0, and the previous track was removed after exceeding its allowed lost-frame duration.

The final BoT-SORT configuration improved overall tracking consistency, but the original identity of the selected vehicle was still not fully preserved across this long occlusion.

This case demonstrates an important limitation of conventional motion-based association when observations become unreliable before a prolonged full occlusion.

## Evaluation Protocol

The custom evaluation pipeline uses:

| Parameter | Value |
|---|---|
| Matching algorithm | Class-aware Hungarian assignment |
| IoU matching threshold | 0.50 |
| Ignore Region overlap threshold | 0.50 |
| Evaluated classes | Car, Bus |
| Number of frames | 2,635 |

Ground Truth annotations and predictions are matched one-to-one using class-aware IoU matching.

Unmatched predictions with at least 50% of their bounding-box area covered by a dataset Ignore Region are excluded from evaluation.

This is a custom evaluation policy implemented for this project. It should not be interpreted as the official UA-DETRAC evaluation procedure.

The evaluation script reports:

- MOTA
- MOTP
- IDF1
- ID Precision
- ID Recall
- ID Switches
- Fragmentations
- False Positives
- False Negatives

### Run Evaluation

```bash
# Evaluate final tracking predictions against the prepared Ground Truth.
python src/evaluation/evaluate.py \
    --predictions data/outputs/final_tracking_predictions.csv \
    --ground-truth data/annotations/ground_truth_eval.csv \
    --ignored-regions data/annotations/ignored_regions.csv \
    --output-dir data/outputs/evaluation \
    --iou-threshold 0.5 \
    --ignore-threshold 0.5 \
    --image-width 960 \
    --image-height 540 \
    --total-frames 2635 \
    --classes car bus
```

## Limitations

- Evaluation was performed on one UA-DETRAC sequence.
- The detector uses pretrained YOLO11n weights without dataset-specific fine-tuning.
- Quantitative evaluation is restricted to Car and Bus categories.
- Van annotations are mapped to the Car category.
- Ignore Region handling uses a custom overlap policy.
- The complete official UA-DETRAC benchmark protocol is not implemented.
- Long-term full occlusion can still cause identity discontinuities.
- YOLO-extracted appearance features did not improve tracking performance in the tested ReID configuration.
- Results should not be generalized beyond the tested sequence and configurations.

## Future Improvements

Potential extensions include:

- Evaluation on additional traffic sequences.
- More comprehensive detection metrics.
- HOTA evaluation.
- Dedicated vehicle Re-Identification models.
- Improved handling of long-term occlusion.
- Inference speed and tracking latency optimization.



## Author
**Amin Beigli**

GitHub: [amin-data](https://github.com/amin-data)