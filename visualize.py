import cv2
import pandas as pd
import ast
import math


def draw_border(img, top_left, bottom_right,
                color=(0, 255, 0), thickness=10,
                lx=200, ly=200):
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1 + lx, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + ly), color, thickness)

    cv2.line(img, (x1, y2), (x1 + lx, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - ly), color, thickness)

    cv2.line(img, (x2, y1), (x2 - lx, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + ly), color, thickness)

    cv2.line(img, (x2, y2), (x2 - lx, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - ly), color, thickness)


def parse_bbox(s):
    try:
        if isinstance(s, (list, tuple)):
            vals = list(map(float, s))
        else:
            s = str(s).strip()
            if s.startswith("["):
                vals = list(map(float, ast.literal_eval(s)))
            else:
                vals = list(map(float, s.replace(",", " ").split()))

        if len(vals) != 4:
            return None

        if any(math.isnan(v) or math.isinf(v) for v in vals):
            return None

        return vals
    except Exception:
        return None


# ---------------- LOAD DATA ----------------
results = pd.read_csv("ans_interpolated.csv")
cap = cv2.VideoCapture("sample.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "out.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (fw, fh)
)

# ---------------- CACHE BEST LICENSE PLATE PER CAR ----------------
plate_cache = {}

for car_id in results["car_id"].unique():
    rows = results[
        (results["car_id"] == car_id) &
        (results["license_number_score"].astype(float) > 0)
    ]

    if rows.empty:
        continue

    best = rows.loc[rows["license_number_score"].astype(float).idxmax()]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(best["frame_nmr"]))
    ret, frame = cap.read()
    if not ret:
        continue

    bbox = parse_bbox(best["license_plate_bbox"])
    if bbox is None:
        continue

    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        continue

    h, w = crop.shape[:2]
    new_w = int(w * 300 / max(1, h))
    crop = cv2.resize(crop, (new_w, 300))

    plate_cache[car_id] = {
        "text": best["license_number"],
        "crop": crop
    }

# ---------------- DRAW VIDEO ----------------
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
frame_no = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_no += 1
    rows = results[results["frame_nmr"] == frame_no]

    for _, r in rows.iterrows():
        car_bbox = parse_bbox(r["car_bbox"])
        if car_bbox is None:
            continue

        cx1, cy1, cx2, cy2 = map(int, car_bbox)
        cx1, cy1 = max(0, cx1), max(0, cy1)
        cx2, cy2 = min(fw, cx2), min(fh, cy2)

        draw_border(frame, (cx1, cy1), (cx2, cy2), thickness=18)

        lp_bbox = parse_bbox(r["license_plate_bbox"])
        if lp_bbox:
            lx1, ly1, lx2, ly2 = map(int, lp_bbox)
            lx1, ly1 = max(0, lx1), max(0, ly1)
            lx2, ly2 = min(fw, lx2), min(fh, ly2)
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 0, 255), 4)

        info = plate_cache.get(r["car_id"])
        if info is None:
            continue

        crop = info["crop"]
        text = info["text"]
        H, Wc = crop.shape[:2]

        y_top = cy1 - H - 70
        if y_top <= 0:
            continue

        x_mid = (cx1 + cx2) // 2 - Wc // 2

        # ---- CLIP PASTE REGION SAFELY ----
        x_start = max(0, x_mid)
        x_end = min(fw, x_mid + Wc)
        crop_x_start = x_start - x_mid
        crop_x_end = crop_x_start + (x_end - x_start)

        if x_end <= x_start:
            continue

        crop_slice = crop[:, crop_x_start:crop_x_end]

        frame[y_top:y_top + H, x_start:x_end] = crop_slice

        cv2.rectangle(
            frame,
            (x_start, y_top - 50),
            (x_end, y_top),
            (255, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            text,
            (x_start + 10, y_top - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 0),
            3
        )

    out.write(frame)

cap.release()
out.release()
