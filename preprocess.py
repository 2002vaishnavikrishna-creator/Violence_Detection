import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications import ResNet50
from tqdm import tqdm

FRAME_SIZE = (224, 224)
SEQUENCE_LENGTH = 20
DATASET_PATH = r"C:\Users\hp\Desktop\VIOLENCE\SCVD"


def extract_frames(video_path, num_frames=SEQUENCE_LENGTH):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    for idx in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, FRAME_SIZE)
        frame = img_to_array(frame) / 255.0
        frames.append(frame)
    cap.release()

    while len(frames) < num_frames:
        frames.append(np.zeros((FRAME_SIZE[0], FRAME_SIZE[1], 3)))

    return np.array(frames)


# Feature extraction using ResNet50
def extract_features(video_frames, model):
    return model.predict(video_frames, batch_size=SEQUENCE_LENGTH, verbose=0)


def load_dataset():
    videos, labels = [], []
    classes = ['Train/Normal', 'Train/Violence', 'Train/Weaponized']
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')  # Load ResNet50

    for label in classes:
        label_path = os.path.join(DATASET_PATH, 'SCVD_converted', label)
        if not os.path.exists(label_path):
            continue

        for video_file in tqdm(os.listdir(label_path), desc=f"Processing {label}"):
            video_path = os.path.join(label_path, video_file)
            frames = extract_frames(video_path)
            feature_vector = extract_features(frames, base_model)  # Pass `base_model`
            videos.append(feature_vector)
            labels.append(label)

    return np.array(videos), np.array(labels)
