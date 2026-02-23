import face_recognition
import cv2
import time
from config import FRAME_SCALE

class FaceEngine:
    def __init__(self):
        self.face_start_time = None

    def process_frame(self, frame):
        small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        return locations, encodings

    def update_timer(self, detected):
        if detected:
            if self.face_start_time is None:
                self.face_start_time = time.time()
        else:
            self.face_start_time = None

    def is_stable(self, stable_time):
        if self.face_start_time is None:
            return False
        return (time.time() - self.face_start_time) >= stable_time