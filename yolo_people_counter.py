import cv2
import time
import pandas as pd
from ultralytics import YOLO
from datetime import datetime

# ------------------ CONFIG ------------------
MODEL_PATH = "yolov8n.pt"   # Nano model for faster inference
CSV_FILE = "people_count_log.csv"
# --------------------------------------------

# Load YOLO model
model = YOLO(MODEL_PATH)

# Open webcam (for Mac users we need CAP_AVFOUNDATION)
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

# List to store CSV log data
log_data = []

prev_time = 0

print("Press ESC to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()

    # Run YOLO inference
    results = model(frame, stream=True)

    people_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            # COCO class 0 = person
            if cls == 0:
                people_count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{conf:.2f}",
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # FPS calculation
    end = time.time()
    fps = 1 / (end - start)

    # Overlay count and FPS
    cv2.putText(frame, f"People: {people_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Log data once per second
    now = time.time()
    if now - prev_time >= 1:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_data.append([timestamp, people_count, int(fps)])
        prev_time = now

    cv2.imshow("YOLOv8 People Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# Save CSV file
df = pd.DataFrame(log_data, columns=["Timestamp", "People_Count", "FPS"])
df.to_csv(CSV_FILE, index=False)

print(f"Data saved to {CSV_FILE}")

cap.release()
cv2.destroyAllWindows()