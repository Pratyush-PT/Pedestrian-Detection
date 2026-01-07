# Real-Time Pedestrian Detection using YOLOv8 and OpenCV

This project implements a real-time pedestrian detection system using YOLOv8 and OpenCV with live webcam input. It detects people in each video frame, draws bounding boxes with confidence scores, and can be extended for basic crowd monitoring and analytics.

The objective of this project is to understand how modern object detection models can be integrated into an end-to-end real-time computer vision pipeline.

---

## Features

* Real-time pedestrian detection using webcam
* YOLOv8 deep learning–based object detection
* Bounding box visualization with confidence scores
* Lightweight nano model for faster inference
* Optional people counting, FPS display, and CSV logging

---

## Tech Stack

* Python
* OpenCV
* YOLOv8 (Ultralytics)

---

## How It Works

1. Captures live video frames from the webcam using OpenCV.
2. Sends each frame to the YOLOv8 model for object detection.
3. Filters detections to keep only the person class.
4. Draws bounding boxes and confidence scores on detected pedestrians.
5. Displays the processed video stream in real time.
6. (Extended version) Logs people count and FPS to a CSV file for analytics.

---

## Project Structure

```
Pedestrian-Detection/
│
├── yolo_webcam_people.py        # Real-time pedestrian detection
├── yolo_people_counter.py       # Detection with people count, FPS and CSV logging
├── README.md
└── .gitignore
```

---

## Installation

Install the required dependencies using pip:

```bash
pip install ultralytics opencv-python pandas
```

---

## How to Run

### Run Pedestrian Detection

```bash
python yolo_webcam_people.py
```

### Run People Counter with CSV Logging

```bash
python yolo_people_counter.py
```

Press ESC to stop the program.

---

## Output

### Run Pedestrian Detection

```bash
python yolo_webcam_people.py
```

### Run People Counter with CSV Logging

```bash
python yolo_people_counter.py
```

Press ESC to stop the program.

---

## Output

* Live webcam window with:

  * Bounding boxes on detected pedestrians
  * Confidence scores
  * People count (counter version)
  * FPS display

* CSV file containing:

  * Timestamp
  * Number of people
  * FPS values

The CSV file is saved when the program exits.

---
