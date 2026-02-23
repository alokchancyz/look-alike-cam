import pickle
import face_recognition
import numpy as np

class Comparator:
    def __init__(self, encodings_path):
        with open(encodings_path, "rb") as f:
            self.known_encodings, self.known_names = pickle.load(f)

    def find_best_match(self, face_encoding):
        distances = face_recognition.face_distance(self.known_encodings, face_encoding)
        idx = np.argmin(distances)

        return self.known_names[idx], distances[idx]