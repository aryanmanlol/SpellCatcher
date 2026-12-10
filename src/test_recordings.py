import os
import numpy as np
import pandas as pd
import joblib

from scipy.interpolate import interp1d

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "data", "imu_recordings")
MODEL_PATH = os.path.join(BASE_DIR, "models", "imu_spell_model.pkl")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
labels = bundle["labels"]

def prepare_recording(csv_path):
    df = pd.read_csv(csv_path)

    channels = [
        f"channel_{i}" for i in range(1, 10)
    ]

    data = df[channels].values.astype(float)

    old_time = np.linspace(0, 1, len(data))
    new_time = np.linspace(0, 1, 64)

    resampled = np.zeros((64, 9))

    for i in range(9):
        interpolator = interp1d(old_time, data[:, i])
        resampled[:, i] = interpolator(new_time)

    return resampled.flatten().reshape(1, -1)

print("\nTESTING SAVED RECORDINGS\n")

for folder in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder)

    if not os.path.isdir(folder_path):
        continue

    for filename in os.listdir(folder_path):
        if not filename.endswith(".csv"):
            continue

        path = os.path.join(folder_path, filename)

        try:
            X = prepare_recording(path)

            prediction_index = int(model.predict(X)[0])

            prediction = labels[prediction_index]

            probabilities = model.predict_proba(X)[0]
            confidence = max(probabilities) * 100

            result = "CORRECT" if prediction == folder else "WRONG"

            print(
                f"Actual: {folder:22} "
                f"Predicted: {prediction:22} "
                f"Confidence: {confidence:.1f}% "
                f"{result}"
            )

        except Exception as e:
            print(f"Error in {filename}: {e}")