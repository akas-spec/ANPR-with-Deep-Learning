import csv
import numpy as np
from scipy.interpolate import interp1d

def parse_bbox(s):
    return list(map(float, s.strip("[]").split(",")))

def interpolate(data):
    output = []
    car_ids = sorted(set(int(float(r["car_id"])) for r in data))

    for cid in car_ids:
        rows = [r for r in data if int(float(r["car_id"])) == cid]
        rows.sort(key=lambda x: int(x["frame_nmr"]))

        frames = np.array([int(r["frame_nmr"]) for r in rows])
        car_bb = np.array([parse_bbox(r["car_bbox"]) for r in rows])
        lp_bb = np.array([parse_bbox(r["license_plate_bbox"]) for r in rows])

        full_frames = np.arange(frames[0], frames[-1] + 1)

        if len(frames) < 2:
          continue
        car_interp = interp1d(
            frames,
            car_bb,
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate")


        lp_interp = interp1d(
          frames,
          lp_bb,
          axis=0,
          kind="linear",
          bounds_error=False,
          fill_value="extrapolate")


        for f in full_frames:
            row = {
                "frame_nmr": f,
                "car_id": cid,
                "car_bbox": car_interp(f).tolist(),
                "license_plate_bbox": lp_interp(f).tolist(),
                "license_plate_bbox_score": "0",
                "license_number": "0",
                "license_number_score": "0"
            }

            if f in frames:
                orig = next(r for r in rows if int(r["frame_nmr"]) == f)
                row.update({
                    "license_plate_bbox_score": orig["license_plate_bbox_score"],
                    "license_number": orig["license_number"],
                    "license_number_score": orig["license_number_score"]
                })

            output.append(row)

    return output

with open("ans.csv") as f:
    data = list(csv.DictReader(f))

out = interpolate(data)

with open("ans_interpolated.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=out[0].keys())
    writer.writeheader()
    writer.writerows(out)
