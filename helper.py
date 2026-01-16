import string
import easyocr
import csv

reader = easyocr.Reader(['en'], gpu=False)

DICT_CHAR_TO_INT = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
DICT_INT_TO_CHAR = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}

def get_car_plate(track_ids, lp):
    lx1, ly1, lx2, ly2, *_ = lp
    for xc1, yc1, xc2, yc2, car_id in track_ids:
        if lx1 >= xc1 and ly1 >= yc1 and lx2 <= xc2 and ly2 <= yc2:
            return xc1, yc1, xc2, yc2, car_id
    return -1, -1, -1, -1, -1

def write_csv(results, output_path):
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_nmr",
            "car_id",
            "car_bbox",
            "license_plate_bbox",
            "license_plate_bbox_score",
            "license_number",
            "license_number_score"
        ])

        for frame_nmr in results:
            for car_id in results[frame_nmr]:
                d = results[frame_nmr][car_id]
                writer.writerow([
                    frame_nmr,
                    car_id,
                    d["car"]["bbox"],
                    d["license_plate"]["bbox"],
                    d["license_plate"]["bbox_score"],
                    d["license_plate"]["text"],
                    d["license_plate"]["text_score"]
                ])

def license_complies_format(text):
    if len(text) != 7:
        return False

    return (
        (text[0] in string.ascii_uppercase or text[0] in DICT_INT_TO_CHAR) and
        (text[1] in string.ascii_uppercase or text[1] in DICT_INT_TO_CHAR) and
        (text[2].isdigit() or text[2] in DICT_CHAR_TO_INT) and
        (text[3].isdigit() or text[3] in DICT_CHAR_TO_INT) and
        (text[4] in string.ascii_uppercase or text[4] in DICT_INT_TO_CHAR) and
        (text[5] in string.ascii_uppercase or text[5] in DICT_INT_TO_CHAR) and
        (text[6] in string.ascii_uppercase or text[6] in DICT_INT_TO_CHAR)
    )

def format_license(text):
    corrected = []
    for i, ch in enumerate(text):
        if i in (0, 1, 4, 5, 6):
            corrected.append(DICT_INT_TO_CHAR.get(ch, ch))
        else:
            corrected.append(DICT_CHAR_TO_INT.get(ch, ch))
    return ''.join(corrected)

def read_license_plate(plate_crop):
    detections = reader.readtext(plate_crop)
    valid = []

    for _, text, score in detections:
        text = text.upper().replace(" ", "")
        if license_complies_format(text):
            valid.append((format_license(text), score))

    if not valid:
        return None, None

    return max(valid, key=lambda x: x[1])
