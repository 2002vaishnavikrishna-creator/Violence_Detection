from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

from feature_extraction import load_dataset
from preprocess import SEQUENCE_LENGTH

# Extract dataset features using ResNet50
X, y = load_dataset()  # This should return extracted ResNet features

# Encode labels
y = LabelEncoder().fit_transform(y)

# Reshape X to match LSTM expected input shape: (num_samples, SEQUENCE_LENGTH, feature_dim)
X = np.array(X).reshape(-1, SEQUENCE_LENGTH, 2048)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define LSTM model
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, 2048)),
    LSTM(64, return_sequences=False),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_test, y_test))
model.save("violence_detection_model.h5")
