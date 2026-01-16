from ultralytics import YOLO
import cv2
import numpy as np
from sort.sort import Sort
from helper import *

mot_tracker = Sort()
car_model = YOLO("yolov8n.pt")
plate_model = YOLO("./models/license_plate.pt")

cap = cv2.VideoCapture("sample.mp4")
frame_nmr = 0
vehicles = [2, 3, 5, 7]
results = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_nmr += 1
    results[frame_nmr] = {}

    detections = car_model(frame)[0]
    cars = []

    for x1, y1, x2, y2, score, cls in detections.boxes.data.tolist():
        if int(cls) in vehicles:
            cars.append([x1, y1, x2, y2, score])

    if not cars:
        continue

    track_ids = mot_tracker.update(np.array(cars))

    plates = plate_model(frame)[0]
    for lp in plates.boxes.data.tolist():
        xc1, yc1, xc2, yc2, car_id = get_car_plate(track_ids, lp)
        if car_id == -1:
            continue

        lx1, ly1, lx2, ly2, lscore, _ = lp
        crop = frame[int(ly1):int(ly2), int(lx1):int(lx2)]
        if crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        text, score = read_license_plate(thresh)
        if text is None:
            continue

        results[frame_nmr][car_id] = {
            "car": {"bbox": [xc1, yc1, xc2, yc2]},
            "license_plate": {
                "bbox": [lx1, ly1, lx2, ly2],
                "bbox_score": lscore,
                "text": text,
                "text_score": score
            }
        }

write_csv(results, "ans.csv")
cap.release()
