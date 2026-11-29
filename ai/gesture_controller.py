
import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import threading

from collections import deque, Counter


BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")

CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 5


class GestureController:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.prediction_history = deque(maxlen=SMOOTHING_WINDOW)

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.cap = self.find_camera()

        self.command = "NONE"
        self.latest_frame = None

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        if self.cap is not None:
            self.thread = threading.Thread(
                target=self.process_camera,
                daemon=True
            )
            self.thread.start()
        else:
            print("AI kontrola nije dostupna - kamera nije pronađena.")

    def find_camera(self):
        for i in range(10):
            cap = cv2.VideoCapture(i)

            if cap.isOpened():
                success, frame = cap.read()

                if success:
                    print(f"AI kamera pronađena na indeksu {i}")
                    return cap

            cap.release()

        return None

    def extract_landmarks(self, hand_landmarks):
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

    def _get_command(self):
        success, frame = self.cap.read()

        if not success:
            self.prediction_history.clear()
            return "NONE", None

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb_frame)

        display_text = "NEMA RUKE"
        command = "NONE"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )

            features = self.extract_landmarks(hand_landmarks)

            if features is not None:
                feature_names = [
                    f"feature_{i}" for i in range(63)
                ]

                input_data = pd.DataFrame(
                    [features],
                    columns=feature_names
                )

                probabilities = self.model.predict_proba(input_data)[0]

                best_index = np.argmax(probabilities)
                prediction = self.model.classes_[best_index]
                confidence = probabilities[best_index]

                if confidence >= CONFIDENCE_THRESHOLD:
                    self.prediction_history.append(prediction)
                else:
                    self.prediction_history.append("NONE")

                counts = Counter(self.prediction_history)
                smoothed_prediction, votes = counts.most_common(1)[0]

                if smoothed_prediction != "NONE" and votes >= 3:
                    command = smoothed_prediction
                    display_text = (
                        f"{command} ({confidence * 100:.1f}%)"
                    )
                else:
                    display_text = "NEODREDENO"
            else:
                self.prediction_history.clear()
                display_text = "NEODREDENO"

        else:
            self.prediction_history.clear()

        cv2.putText(
            frame,
            display_text,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        return command, frame

    def process_camera(self):
        while not self.stop_event.is_set():
            command, frame = self._get_command()

            with self.lock:
                self.command = command

                if frame is not None:
                    self.latest_frame = frame

    def get_command(self):
        with self.lock:
            return self.command

    def update_preview(self):
        with self.lock:
            frame = (
                self.latest_frame.copy()
                if self.latest_frame is not None
                else None
            )

        if frame is not None:
            cv2.imshow("AI Gesture Camera", frame)
            cv2.waitKey(1)

    def close(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        if self.cap is not None:
            self.cap.release()

        self.hands.close()
        cv2.destroyAllWindows()
