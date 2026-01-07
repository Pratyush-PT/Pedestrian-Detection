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

## Sample Code (for README Reference)

### YOLOv8 Webcam Pedestrian Detection

```python
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Pedestrian Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
```

### People Counter with FPS and CSV Logging

```python
import cv2
import time
import pandas as pd
from ultralytics import YOLO
from datetime import datetime

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

log_data = []
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    results = model(frame, stream=True)

    people_count = 0

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                people_count += 1

    fps = 1 / (time.time() - start)

    cv2.putText(frame, f"People: {people_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    if time.time() - prev_time >= 1:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_data.append([timestamp, people_count, int(fps)])
        prev_time = time.time()

    cv2.imshow("YOLOv8 People Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

pd.DataFrame(log_data, columns=["Timestamp", "People_Count", "FPS"]).to_csv(
    "people_count_log.csv", index=False
)
```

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
