
import cv2
import mediapipe as mp
import os
import time
import csv

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "hand_landmarker.task"

DATASET_PATH = BASE_DIR / "data" / "spell_patterns"

SPELLS = {
    "1": "Lumos",
    "2": "Expelliarmus",
    "3": "Wingardium_Leviosa"
}

print("Project directory:", BASE_DIR)
print("Model location:", MODEL_PATH)
print("Dataset location:", DATASET_PATH)


# ==========================================
# 2. CREATE DATASET FOLDERS
# ==========================================

try:

    # Create parent folders
    os.makedirs(str(DATASET_PATH), exist_ok=True)

    # Create individual spell folders
    for spell in SPELLS.values():

        spell_folder = DATASET_PATH / spell

        os.makedirs(
            str(spell_folder),
            exist_ok=True
        )

    print("Dataset folders created successfully!")

except OSError as error:

    print("Folder creation failed:", error)
    raise


# ==========================================
# 3. CHECK MODEL FILE
# ==========================================

if not MODEL_PATH.is_file():

    raise FileNotFoundError(
        f"Hand Landmarker model missing: {MODEL_PATH}"
    )


# ==========================================
# 4. INITIALIZE MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),

    running_mode=RunningMode.VIDEO,

    num_hands=1,

    min_hand_detection_confidence=0.7,

    min_hand_presence_confidence=0.7,

    min_tracking_confidence=0.7

)


# ==========================================
# 5. HAND CONNECTIONS
# ==========================================

HAND_CONNECTIONS = [

    (0, 1), (1, 2), (2, 3), (3, 4),

    (0, 5), (5, 6), (6, 7), (7, 8),

    (5, 9), (9, 10), (10, 11), (11, 12),

    (9, 13), (13, 14), (14, 15), (15, 16),

    (13, 17), (0, 17), (17, 18),

    (18, 19), (19, 20)

]


# ==========================================
# 6. RECORDING VARIABLES
# ==========================================

points = []

pixel_points = []

recording = False

current_spell = None

start_time = None


# ==========================================
# 7. SAVE GESTURE FUNCTION
# ==========================================

def save_gesture(spell, gesture_points):

    if len(gesture_points) < 10:

        print("Not enough movement points!")
        print("Please record the gesture again.")

        return False

    spell_folder = DATASET_PATH / spell

    os.makedirs(
        str(spell_folder),
        exist_ok=True
    )

    # Find the next available sample number
    existing_files = list(
        spell_folder.glob("gesture_*.csv")
    )

    sample_numbers = []

    for file in existing_files:

        try:
            number = int(
                file.stem.split("_")[-1]
            )

            sample_numbers.append(number)

        except ValueError:
            continue

    next_number = (
        max(sample_numbers, default=0) + 1
    )

    filename = (
        spell_folder /
        f"gesture_{next_number:03d}.csv"
    )

    try:

        with open(
            filename,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "point_index",
                "x",
                "y",
                "time_ms"
            ])

            writer.writerows(gesture_points)

        print("\nGesture saved successfully!")
        print("Spell:", spell)
        print("File:", filename)
        print("Total points:", len(gesture_points))

        return True

    except OSError as error:

        print("Error saving gesture:", error)

        return False


# ==========================================
# 8. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Cannot access webcam!")

    raise SystemExit


print("\n================================")
print("SPELLCATCHER DATASET RECORDER")
print("================================")

print("1 = Record Lumos")
print("2 = Record Expelliarmus")
print("3 = Record Wingardium Leviosa")

print("S = Save current gesture")
print("C = Cancel current gesture")
print("Q = Quit")

print("================================\n")


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

try:

    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            # Read webcam
            success, frame = cap.read()

            if not success:

                print("Unable to read webcam frame.")
                break

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate video timestamp
            timestamp = (
                time.monotonic_ns() // 1_000_000
            )

            # Detect hand
            results = landmarker.detect_for_video(
                mp_image,
                timestamp
            )


            # ==================================
            # 10. HAND DETECTION
            # ==================================

            if results.hand_landmarks:

                for hand in results.hand_landmarks:

                    # Draw hand connections
                    for start, end in HAND_CONNECTIONS:

                        x1 = int(hand[start].x * width)
                        y1 = int(hand[start].y * height)

                        x2 = int(hand[end].x * width)
                        y2 = int(hand[end].y * height)

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (255, 0, 0),
                            2
                        )

                    # Get index fingertip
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

                    # Record only during active recording
                    if recording:

                        elapsed = (
                            time.monotonic_ns() // 1_000_000
                            - start_time
                        )

                        # Save normalized coordinates
                        points.append([
                            len(points),
                            round(tip.x, 6),
                            round(tip.y, 6),
                            elapsed
                        ])

                        # Save pixel coordinates for trail
                        pixel_points.append((x, y))


            # ==================================
            # 11. DRAW MOVEMENT TRAIL
            # ==================================

            for i in range(1, len(pixel_points)):

                cv2.line(
                    frame,
                    pixel_points[i - 1],
                    pixel_points[i],
                    (0, 255, 0),
                    3
                )


            # ==================================
            # 12. DISPLAY RECORDING STATUS
            # ==================================

            if recording:

                status = f"RECORDING: {current_spell}"

                color = (0, 0, 255)

            else:

                status = "READY - Press 1, 2 or 3"

                color = (0, 255, 0)


            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Recorded Points: {len(points)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "1:Lumos  2:Expelliarmus  3:Wingardium",
                (20, height - 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "S:Save  C:Cancel  Q:Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )


            # ==================================
            # 13. DISPLAY WEBCAM
            # ==================================

            cv2.imshow(
                "SpellCatcher - Dataset Recorder",
                frame
            )


            # ==================================
            # 14. KEYBOARD CONTROLS
            # ==================================

            key = cv2.waitKey(1) & 0xFF


            # Start recording
            if key in (ord('1'), ord('2'), ord('3')):

                if not recording:

                    current_spell = SPELLS[chr(key)]

                    recording = True

                    points = []

                    pixel_points = []

                    start_time = (
                        time.monotonic_ns() // 1_000_000
                    )

                    print(
                        f"\nRecording started: {current_spell}"
                    )


            # Save gesture
            elif key == ord('s'):

                if recording:

                    recording = False

                    save_gesture(
                        current_spell,
                        points
                    )

                    current_spell = None

                    points = []

                    pixel_points = []


            # Cancel gesture
            elif key == ord('c'):

                if recording:

                    print("Recording cancelled!")

                recording = False

                current_spell = None

                points = []

                pixel_points = []


            # Quit application
            elif key == ord('q'):

                print("SpellCatcher stopped.")

                break


finally:

    cap.release()

    cv2.destroyAllWindows()

    print("Webcam released.")
