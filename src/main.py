import cv2
import time
import os
from collections import Counter

from config import *
from face_engine import FaceEngine
from comparator import Comparator
from ui import create_display, draw_face_box

DATASET_PATH = "../dataset"
ENCODINGS_PATH = "../data/encodings.pkl"

video = cv2.VideoCapture(0)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

face_engine = FaceEngine()
comparator = Comparator(ENCODINGS_PATH)

mode = "detect"
result_start = None
best_match = None
best_match_image = None
result_frame = None

print("Lookalike Cam started. Press 'q' to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        break

    live_frame = frame.copy()

    if mode == "detect":
        locations, encodings = face_engine.process_frame(live_frame)
        detected = len(locations) > 0
        face_engine.update_timer(detected)

        if detected:
            draw_face_box(live_frame, locations[0])
            if face_engine.is_stable(STABLE_TIME):
                mode = "scan"
                print("Scanning...")

    elif mode == "scan":
        predictions = []
        start_time = time.time()
        last_frame = None

        while time.time() - start_time < SCAN_DURATION:
            ret, temp_frame = video.read()
            if not ret:
                continue

            # Show live feed during scan
            temp_display = create_display(temp_frame, mode="scan")
            cv2.imshow("Celebrity Lookalike Cam", temp_display)
            cv2.waitKey(1)

            locations, encodings = face_engine.process_frame(temp_frame)
            if len(encodings) == 0:
                continue

            name, dist = comparator.find_best_match(encodings[0])
            if dist < DISTANCE_THRESHOLD:
                predictions.append(name)
                last_frame = temp_frame.copy()

        if len(predictions) < MIN_VOTES:
            mode = "detect"
            continue

        # Find most common name
        name_counts = Counter(predictions)
        best_match, count = name_counts.most_common(1)[0]

        # Load celebrity image
        celeb_folder = os.path.join(DATASET_PATH, best_match)
        if os.path.exists(celeb_folder):
            images = sorted(os.listdir(celeb_folder))
            if images:
                celeb_img_path = os.path.join(celeb_folder, images[0])
                best_match_image = cv2.imread(celeb_img_path)
                best_match_image = cv2.resize(best_match_image, (DISPLAY_WIDTH//2, DISPLAY_HEIGHT - BANNER_HEIGHT))
            else:
                best_match_image = None
        else:
            best_match_image = None

        result_frame = last_frame if last_frame is not None else live_frame.copy()
        result_start = time.time()
        mode = "result"
        print(f"Match: {best_match}")

    elif mode == "result":
        if time.time() - result_start > RESULT_TIME:
            mode = "detect"
            best_match_image = None
            result_frame = None

    # Create display based on mode
    if mode == "result" and best_match_image is not None:
        display = create_display(result_frame,
                               celeb_image=best_match_image,
                               celeb_name=best_match)
    else:
        display = create_display(live_frame, mode=mode)

    cv2.imshow("Celebrity Lookalike Cam", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()