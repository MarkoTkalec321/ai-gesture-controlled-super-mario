
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import os

from collections import deque, Counter


# Load trained model
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")

model = joblib.load(MODEL_PATH)


# Prediction settings
CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 5

prediction_history = deque(maxlen=SMOOTHING_WINDOW)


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

    wrist = hand_landmarks.landmark[0]

    for landmark in hand_landmarks.landmark:
        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        points.append([x, y, z])

    points = np.array(points)

    scale = np.max(np.linalg.norm(points[:, :2], axis=1))

    if scale == 0:
        return None

    points = points / scale

    return points.flatten()


cap = find_camera()

if cap is None:
    hands.close()
    exit()


print("Prepoznavanje gesti pokrenuto. Pritisni Q za izlaz.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Greška pri dohvaćanju slike.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb_frame)

        prediction_text = "NEMA RUKE"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_landmarks(hand_landmarks)

            if features is not None:

                # Create DataFrame with the same feature names
                feature_names = [
                    f"feature_{i}" for i in range(63)
                ]

                input_data = pd.DataFrame(
                    [features],
                    columns=feature_names
                )

                # Predict gesture
                probabilities = model.predict_proba(input_data)[0]

                best_index = np.argmax(probabilities)
                prediction = model.classes_[best_index]
                confidence = probabilities[best_index]

                # Apply confidence threshold
                if confidence >= CONFIDENCE_THRESHOLD:
                    prediction_history.append(prediction)
                else:
                    prediction_history.append("NONE")

                # Majority vote smoothing
                counts = Counter(prediction_history)

                smoothed_prediction, votes = counts.most_common(1)[0]

                if smoothed_prediction != "NONE" and votes >= 3:
                    prediction_text = (
                        f"{smoothed_prediction} "
                        f"({confidence * 100:.1f}%)"
                    )
                else:
                    prediction_text = "NEODREDENO"

        else:
            # Clear history when no hand is detected
            prediction_history.clear()

        cv2.putText(
            frame,
            prediction_text,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
