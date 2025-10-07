 # train.py
# Usage: python train.py
import cv2
import numpy as np
import os
import sqlite3
from pathlib import Path

DATA_DIR = "face_data"
TRAINER_PATH = "trainer.yml"

def get_images_and_labels(data_dir):
    image_paths = []
    for person_folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, person_folder)
        if not os.path.isdir(folder_path):
            continue
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(folder_path, file))
    faces = []
    ids = []
    for image_path in image_paths:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        # parent folder name is person id
        person_id = int(Path(image_path).parent.name)
        faces.append(img)
        ids.append(person_id)
    return faces, ids

def train():
    faces, ids = get_images_and_labels(DATA_DIR)
    if len(faces) == 0:
        print("No training data found in", DATA_DIR)
        return
    recognizer = None
    # create LBPH recognizer
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        raise RuntimeError("cv2.face module is not available. Make sure opencv-contrib-python is installed.")
    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_PATH)
    print(f"Training completed. Saved to {TRAINER_PATH}. Trained on {len(set(ids))} people and {len(faces)} images.")

if __name__ == "__main__":
    train()