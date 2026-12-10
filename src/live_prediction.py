
import socket
import time
import numpy as np
import joblib

from pathlib import Path
from collections import deque


# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "imu_spell_model.pkl"

HOST = "0.0.0.0"
PORT = 2055

SENSOR_COUNT = 9
SAMPLE_RATE = 50

# 3 seconds of sensor data at 50 Hz
WINDOW_SIZE = SAMPLE_RATE * 3

# Model training uses 64 points
NUM_POINTS = 64

# Channels used for initial movement detection
MOTION_CHANNELS = 6

# Calibration
CALIBRATION_SAMPLES = 50
PRE_ROLL_SAMPLES = 10
MOTION_CONFIRMATION = 3

MIN_MOTION_THRESHOLD = 0.15

# Spell activation
CONFIDENCE_THRESHOLD = 0.40
COOLDOWN_SECONDS = 2.5


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
label_names = bundle["labels"]

print("\nSPELLCATCHER MODEL LOADED")
print("Available spells:", label_names)


# ==========================================
# 3. PARSE SENSOR DATA
# ==========================================

def parse_sensor_line(line):

    try:
        values = [
            float(value.strip())
            for value in line.strip().split(",")
        ]

        if len(values) != SENSOR_COUNT:
            return None

        if not np.all(np.isfinite(values)):
            return None

        return values

    except (ValueError, TypeError):
        return None


# ==========================================
# 4. PREPARE GESTURE DATA
# ==========================================

def prepare_gesture(samples):

    data = np.asarray(
        samples,
        dtype=np.float32
    )

    if data.shape != (WINDOW_SIZE, SENSOR_COUNT):
        print("Incorrect gesture data shape:", data.shape)
        return None

    old_positions = np.linspace(
        0, 1, len(data)
    )

    new_positions = np.linspace(
        0, 1, NUM_POINTS
    )

    resampled = np.column_stack([
        np.interp(
            new_positions,
            old_positions,
            data[:, channel]
        )
        for channel in range(SENSOR_COUNT)
    ])

    features = resampled.flatten().reshape(1, -1)

    return features


# ==========================================
# 5. PREDICT SPELL
# ==========================================

def predict_spell(samples):

    features = prepare_gesture(samples)

    if features is None:
        return None, 0.0

    prediction_index = int(
        model.predict(features)[0]
    )

    probabilities = model.predict_proba(features)[0]

    if prediction_index < 0 or prediction_index >= len(label_names):
        print("Invalid prediction index:", prediction_index)
        return None, 0.0

    spell = label_names[prediction_index]

    confidence = float(
        np.max(probabilities)
    )

    print("\n\n========== SPELL PROBABILITIES ==========")

    for name, probability in zip(
        label_names,
        probabilities
    ):
        print(
            f"{name:22s}: {probability * 100:.2f}%"
        )

    print("=========================================")

    return spell, confidence


# ==========================================
# 6. CALCULATE MOVEMENT
# ==========================================

def calculate_motion_score(previous, current):

    previous = np.asarray(
        previous[:MOTION_CHANNELS],
        dtype=np.float32
    )

    current = np.asarray(
        current[:MOTION_CHANNELS],
        dtype=np.float32
    )

    differences = np.abs(current - previous)

    return float(np.mean(differences))


# ==========================================
# 7. CALIBRATE SENSOR
# ==========================================

def calibrate_sensor(first_samples):

    scores = []

    for i in range(1, len(first_samples)):

        score = calculate_motion_score(
            first_samples[i - 1],
            first_samples[i]
        )

        scores.append(score)

    # IMPORTANT: Convert list to NumPy array
    scores = np.asarray(
        scores,
        dtype=np.float32
    )

    median = float(np.median(scores))

    mad = float(
        np.median(np.abs(scores - median))
    )

    threshold = max(
        MIN_MOTION_THRESHOLD,
        median + (5 * mad)
    )

    print("\nIDLE CALIBRATION COMPLETE")
    print(f"Motion threshold: {threshold:.4f}")
    print("Ready to detect gestures!")

    return threshold


# ==========================================
# 8. ACTIVATE SPELL
# ==========================================

last_activation_time = 0


def activate_spell(spell, confidence):

    global last_activation_time

    if spell == "No_Spell":
        print("\nNo spell detected.")
        return

    if confidence < CONFIDENCE_THRESHOLD:
        print("\nConfidence too low. Spell not activated.")
        return

    current_time = time.monotonic()

    if current_time - last_activation_time < COOLDOWN_SECONDS:
        print("\nPlease wait for cooldown.")
        return

    print("\n" + "=" * 45)
    print("             SPELL DETECTED!")
    print("=" * 45)

    print("SPELL:", spell.upper())

    print(
        f"CONFIDENCE: {confidence * 100:.1f}%"
    )

    print("=" * 45)

    last_activation_time = current_time


# ==========================================
# 9. START TCP SERVER
# ==========================================

server = socket.socket(
    socket.AF_INET,
    socket.SOCK_STREAM
)

server.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_REUSEADDR,
    1
)

server.bind((HOST, PORT))
server.listen(1)

print("\nSPELLCATCHER LIVE RECOGNITION")
print("=" * 45)

print("Port:", PORT)
print("Sampling rate:", SAMPLE_RATE, "Hz")
print("Gesture duration:", WINDOW_SIZE / SAMPLE_RATE, "seconds")

print("\nWaiting for Android phone...")
print("Start HyperIMU TCP streaming.")
print("Press CTRL+C to stop.")

print("=" * 45)


# ==========================================
# 10. RECEIVE SENSOR DATA
# ==========================================

conn = None

buffer = ""

total_valid_samples = 0
total_invalid_lines = 0

calibration_data = []

motion_threshold = None

previous_sample = None

pre_roll = deque(
    maxlen=PRE_ROLL_SAMPLES
)

motion_count = 0

recording = False

gesture_samples = []


try:

    conn, address = server.accept()

    print("\nPHONE CONNECTED:", address)
    print("Receiving sensor data...")

    while True:

        received = conn.recv(4096)

        if not received:
            print("\nPhone disconnected.")
            break

        buffer += received.decode(
            "utf-8",
            errors="replace"
        )

        while "\n" in buffer:

            line, buffer = buffer.split("\n", 1)

            line = line.strip()

            if not line:
                continue

            values = parse_sensor_line(line)

            if values is None:
                total_invalid_lines += 1
                continue

            total_valid_samples += 1

            # ----------------------------------
            # CALIBRATION
            # ----------------------------------

            if motion_threshold is None:

                calibration_data.append(values)

                print(
                    f"\rCalibrating: "
                    f"{len(calibration_data)}/{CALIBRATION_SAMPLES}",
                    end="",
                    flush=True
                )

                if len(calibration_data) >= CALIBRATION_SAMPLES:

                    motion_threshold = calibrate_sensor(
                        calibration_data
                    )

                    previous_sample = calibration_data[-1]

                    pre_roll.clear()

                continue

            # ----------------------------------
            # CALCULATE MOVEMENT
            # ----------------------------------

            motion_score = calculate_motion_score(
                previous_sample,
                values
            )

            previous_sample = values

            # ----------------------------------
            # WAIT FOR GESTURE
            # ----------------------------------

            if not recording:

                pre_roll.append(values)

                if motion_score > motion_threshold:
                    motion_count += 1
                else:
                    motion_count = 0

                if motion_count >= MOTION_CONFIRMATION:

                    recording = True

                    gesture_samples = list(pre_roll)

                    motion_count = 0

                    print(
                        "\n\nGESTURE STARTED!"
                    )

                    print(
                        "Recording gesture..."
                    )

                continue

            # ----------------------------------
            # CAPTURE GESTURE
            # ----------------------------------

            gesture_samples.append(values)

            print(
                f"\rRecording: "
                f"{len(gesture_samples)}/{WINDOW_SIZE}",
                end="",
                flush=True
            )

            if len(gesture_samples) >= WINDOW_SIZE:

                print("\n\nGesture captured!")

                spell, confidence = predict_spell(
                    gesture_samples[:WINDOW_SIZE]
                )

                if spell is not None:

                    print(
                        f"\nPrediction: {spell}"
                    )

                    print(
                        f"Confidence: {confidence * 100:.1f}%"
                    )

                    activate_spell(
                        spell,
                        confidence
                    )

                # Reset for the next gesture.
                recording = False

                gesture_samples = []

                pre_roll.clear()

                motion_count = 0

                print("\nWaiting for next gesture...")


except KeyboardInterrupt:

    print("\n\nSpellCatcher stopped by user.")

except Exception as error:

    print("\nERROR:", error)

finally:

    if conn is not None:
        conn.close()

    server.close()

    print("\nTotal valid samples:", total_valid_samples)

    print("Invalid lines:", total_invalid_lines)

    print("Server closed.")
