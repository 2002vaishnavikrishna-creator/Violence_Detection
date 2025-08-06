import numpy as np
from keras.applications import ResNet50
from tensorflow.keras.models import load_model
from feature_extraction import extract_frames, extract_features

CLASSES = ["Normal", "Violence"]


def test_model(video_path):
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    test_frames = extract_frames(video_path)
    test_features = extract_features(test_frames, base_model)  # (SEQUENCE_LENGTH, 2048)
    test_features = np.expand_dims(test_features, axis=0)  # (1, SEQUENCE_LENGTH, 2048)

    model = load_model("violence_detection_model.h5")
    prediction = model.predict(test_features)

    print(f"Raw Prediction Value: {prediction[0][0]}")
    return CLASSES[1] if prediction[0][0] >= 0.5 else CLASSES[0]

