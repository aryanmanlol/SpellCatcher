
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time

from pathlib import Path
from preprocessing import resample_gesture, normalize_gesture


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "spell_model.pkl"

LANDMARKER_PATH = BASE_DIR / "hand_landmarker.task"


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError("Trained spell model not found!")

if not LANDMARKER_PATH.is_file():
    raise FileNotFoundError("Hand Landmarker model not found!")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]

label_names = bundle["label_names"]

print("SpellCatcher model loaded!")
print("Available spells:", label_names)


# ==========================================
# 3. INITIALIZE MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=str(LANDMARKER_PATH)
    ),

    running_mode=RunningMode.VIDEO,

    num_hands=1,

    min_hand_detection_confidence=0.7,

    min_hand_presence_confidence=0.7,

    min_tracking_confidence=0.7
)


# ==========================================
# 4. RECORDING VARIABLES
# ==========================================

recording = False

points = []

trail = []

prediction_text = "Waiting for gesture..."

confidence_text = ""

previous_timestamp = 0


# ==========================================
# 5. PREDICT SPELL FUNCTION
# ==========================================

def predict_spell(gesture_points):

    if len(gesture_points) < 10:

        return "Gesture too short", 0.0

    try:

        # Convert coordinates to NumPy
        gesture = np.array(
            gesture_points,
            dtype=np.float32
        )

        # Resample to 64 points
        gesture = resample_gesture(
            gesture,
            num_points=64
        )

        # Normalize coordinates
        gesture = normalize_gesture(gesture)

        # Extract 128 features
        features = gesture.flatten().reshape(1, -1)

        # Predict spell
        prediction = model.predict(features)[0]

        # Get prediction confidence
        probabilities = model.predict_proba(features)[0]

        confidence = float(
            np.max(probabilities)
        )

        # Convert predicted label to spell name
        spell_name = label_names[int(prediction)]

        return spell_name, confidence

    except (ValueError, IndexError) as error:

        print("Prediction error:", error)

        return "Invalid gesture", 0.0


# ==========================================
# 6. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    raise SystemExit("Cannot access webcam!")


print("\nSPELLCATCHER LIVE RECOGNITION")
print("--------------------------------")
print("R = Start recording gesture")
print("S = Stop and predict spell")
print("C = Clear gesture")
print("Q = Quit")
print("--------------------------------")


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:
                print("Camera frame error!")
                break

            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Convert image to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate increasing timestamp
            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp

            # Detect hand
            results = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            # ==================================
            # 8. TRACK INDEX FINGER
            # ==================================

            if results.hand_landmarks:

                hand = results.hand_landmarks[0]

                tip = hand[8]

                x = int(tip.x * width)

                y = int(tip.y * height)

                # Draw fingertip
                cv2.circle(
                    frame,
                    (x, y),
                    10,
                    (0, 255, 255),
                    -1
                )

                # Record only when active
                if recording:

                    points.append([
                        tip.x,
                        tip.y
                    ])

                    trail.append((x, y))

            # ==================================
            # 9. DRAW MOVEMENT TRAIL
            # ==================================

            for i in range(1, len(trail)):

                cv2.line(
                    frame,
                    trail[i - 1],
                    trail[i],
                    (0, 255, 0),
                    3
                )

            # ==================================
            # 10. DISPLAY STATUS
            # ==================================

            if recording:

                status = "RECORDING GESTURE"

                color = (0, 0, 255)

            else:

                status = "READY - PRESS R"

                color = (0, 255, 0)

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                prediction_text,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            if confidence_text:

                cv2.putText(
                    frame,
                    confidence_text,
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                frame,
                f"Points: {len(points)}",
                (20, height - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "R: Record | S: Predict | C: Clear | Q: Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "SpellCatcher - Live Recognition",
                frame
            )

            # ==================================
            # 11. KEYBOARD CONTROLS
            # ==================================

            key = cv2.waitKey(1) & 0xFF

            # Start recording
            if key == ord('r'):

                if not recording:

                    recording = True

                    points = []

                    trail = []

                    prediction_text = "Drawing..."

                    confidence_text = ""

                    print("\nRecording started!")

            # Stop and predict
            elif key == ord('s'):

                if recording:

                    recording = False

                    print("Processing gesture...")

                    spell, confidence = predict_spell(points)

                    prediction_text = spell.upper()

                    confidence_text = (
                        f"Model confidence: {confidence * 100:.1f}%"
                    )

                    print("\nPREDICTED SPELL:", spell)

                    print(
                        "Model confidence:",
                        f"{confidence * 100:.1f}%"
                    )

            # Clear recording
            elif key == ord('c'):

                recording = False

                points = []

                trail = []

                prediction_text = "Waiting for gesture..."

                confidence_text = ""

                print("Gesture cleared!")

            # Quit
            elif key == ord('q'):

                print("SpellCatcher stopped!")

                break

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("done!")
