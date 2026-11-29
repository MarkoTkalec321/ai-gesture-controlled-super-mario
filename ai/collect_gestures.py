
import cv2
import mediapipe as mp
import csv
import os
import numpy as np

# Gesture labels
GESTURES = {
    "1": "LEFT",
    "2": "RIGHT",
    "3": "JUMP"
}

# CSV file location
CSV_PATH = os.path.join(os.path.dirname(__file__), "gestures.csv")

# MediaPipe initialization
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def find_camera():
    for i in range(10):
        cap = cv2.VideoCapture(i)

        if cap.isOpened():
            success, frame = cap.read()

            if success:
                print(f"Kamera pronađena na indeksu {i}")
                return cap

            cap.release()

    print("Nije pronađena dostupna kamera.")
    return None


def extract_landmarks(hand_landmarks):
    points = []

    # Wrist coordinates (landmark 0)
    wrist = hand_landmarks.landmark[0]

    for landmark in hand_landmarks.landmark:
        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        points.append([x, y, z])

    points = np.array(points)

    # Normalize according to hand size
    scale = np.max(np.linalg.norm(points[:, :2], axis=1))

    if scale == 0:
        return None

    points = points / scale

    return points.flatten()


# Create CSV with header if it doesn't exist
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        header = ["label"] + [
            f"feature_{i}" for i in range(63)
        ]
        writer.writerow(header)


cap = find_camera()

if cap is None:
    hands.close()
    exit()

current_label = None
frame_counter = 0

print("\nKontrole:")
print("1 - Otvoren dlan (LEFT)")
print("2 - Stisnuta šaka (RIGHT)")
print("3 - Palac gore (JUMP)")
print("0 - Pauza")
print("Q - Izlaz")

try:
    with open(CSV_PATH, "a", newline="") as file:
        writer = csv.writer(file)

        while True:
            success, frame = cap.read()

            if not success:
                print("Greška pri dohvaćanju slike.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                if current_label is not None:
                    frame_counter += 1

                    # Save every third frame
                    if frame_counter % 3 == 0:
                        features = extract_landmarks(hand_landmarks)

                        if features is not None:
                            writer.writerow(
                                [current_label] + features.tolist()
                            )
                            file.flush()

            label_text = current_label if current_label else "PAUZA"

            cv2.putText(
                frame,
                f"Gesta: {label_text}",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Gesture Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("0"):
                current_label = None
                print("Prikupljanje pauzirano.")
            elif chr(key) in GESTURES:
                current_label = GESTURES[chr(key)]
                frame_counter = 0
                print(f"Prikupljam: {current_label}")

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print(f"Podaci spremljeni u: {CSV_PATH}")
