
import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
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


cap = find_camera()

if cap is None:
    hands.close()
    exit()

print("Pritisni Q za izlaz.")

while True:
    success, frame = cap.read()

    if not success:
        print("Ne mogu dohvatiti sliku s kamere.")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_frame)

    # Draw landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("MediaPipe Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
