import face_recognition
import os
import pickle

DATASET_PATH = "../dataset"
OUTPUT_PATH = "../data/encodings.pkl"

known_encodings = []
known_names = []

print("Scanning dataset...")

for celeb_name in os.listdir(DATASET_PATH):
    celeb_folder = os.path.join(DATASET_PATH, celeb_name)

    if not os.path.isdir(celeb_folder):
        continue

    print(f"Processing {celeb_name}...")

    for image_name in os.listdir(celeb_folder):
        image_path = os.path.join(celeb_folder, image_name)

        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) == 0:
                continue

            known_encodings.append(encodings[0])
            known_names.append(celeb_name)

        except Exception as e:
            print(f"Skipping {image_name}: {e}")

print("Saving encodings...")

with open(OUTPUT_PATH, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("Done. Encodings cached.")