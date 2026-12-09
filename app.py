
import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize hand detection model
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam!")
    raise SystemExit

print("SpellCatcher started!")
print("Press Q to quit.")

try:
    while True:

        # Read webcam frame
        success, frame = cap.read()

        if not success:
            print("Failed to read webcam frame")
            break

        # Mirror the camera
        frame = cv2.flip(frame, 1)

        # Get frame dimensions
        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Detect hand
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Draw all 21 landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Get index fingertip (landmark 8)
                tip = hand_landmarks.landmark[8]

                # Convert normalized coordinates to pixels
                x = int(tip.x * width)
                y = int(tip.y * height)

                # Draw virtual wand tip
                cv2.circle(
                    frame,
                    (x, y),
                    12,
                    (0, 255, 0),
                    -1
                )

                # Display coordinates
                cv2.putText(
                    frame,
                    f"X: {x} Y: {y}",
                    (x + 15, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        else:
            cv2.putText(
                frame,
                "No hand detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # Display output
        cv2.imshow("SpellCatcher - Virtual Wand", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
