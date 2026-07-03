import tkinter as tk
from tkinter import ttk
import threading
import cv2
import numpy as np
import joblib
from math import sqrt
import mediapipe as mp

# Load the trained model
clf = joblib.load("gesture_model.pkl")

mp_hands = mp.solutions.hands
pairs = [(0, i) for i in range(1, 21)]
running = False

def compute_distances(landmarks):
    distances = []
    for i, j in pairs:
        xi, yi, zi = landmarks[i].x, landmarks[i].y, landmarks[i].z
        xj, yj, zj = landmarks[j].x, landmarks[j].y, landmarks[j].z
        d = sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
        distances.append(d)
    return np.array(distances).reshape(1, -1)

def predict_gesture_thread():
    global running
    cap = cv2.VideoCapture(0)

    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while running:
            ret, frame = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0]
                features = compute_distances(landmarks.landmark)
                probs = clf.predict_proba(features)[0]
                pred = clf.classes_[np.argmax(probs)]
                conf = np.max(probs)
                label = f"{pred} ({conf:.2f})" if conf > 0.9 else "Unknown"

                h, w, _ = frame.shape
                for lm in landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

                cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0) if conf > 0.9 else (0, 0, 255), 2)
                status_label.config(text=f"Detected: {label}")

            cv2.imshow("Live Gesture Prediction", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    status_label.config(text="Stopped.")

def start_prediction():
    global running
    running = True
    status_label.config(text="Starting prediction...")
    threading.Thread(target=predict_gesture_thread, daemon=True).start()

def stop_prediction():
    global running
    running = False
    status_label.config(text="Prediction stopped.")

# GUI setup
app = tk.Tk()
app.title("Live Gesture Predictor")
app.geometry("400x180")

ttk.Label(app, text="Real-Time Hand Gesture Prediction", font=("Arial", 12)).pack(pady=10)

ttk.Button(app, text="Start Prediction", command=start_prediction).pack(pady=10)
ttk.Button(app, text="Stop", command=stop_prediction).pack(pady=5)

status_label = ttk.Label(app, text="Ready.", font=("Arial", 10))
status_label.pack(pady=10)

app.mainloop()
