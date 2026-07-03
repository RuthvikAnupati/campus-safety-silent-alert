import tkinter as tk
from tkinter import ttk
import threading
import time
import cv2
import pandas as pd
from math import sqrt

import mediapipe as mp

mp_hands = mp.solutions.hands

# Wrist to all other joints
pairs = [(0, i) for i in range(1, 21)]
collecting = False
data_buffer = []
gesture_label = "unknown"

def compute_distances(landmarks):
    distances = []
    for i, j in pairs:
        xi, yi, zi = landmarks[i].x, landmarks[i].y, landmarks[i].z
        xj, yj, zj = landmarks[j].x, landmarks[j].y, landmarks[j].z
        distances.append(sqrt((xi - xj)**2 + (yi - yj)**2 + (zi - zj)**2))
    distances.append(gesture_label)
    return distances

def collect_data_thread():
    global data_buffer, collecting
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
        while collecting:
            success, frame = cap.read()
            if not success:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0]
                data_buffer.append(compute_distances(landmarks.landmark))

            cv2.imshow("Collecting Gesture", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    cv2.destroyAllWindows()

def start_collection():
    global collecting, gesture_label, data_buffer
    gesture_label = gesture_entry.get().strip()
    if not gesture_label:
        status_label.config(text="Enter a gesture label.")
        return
    collecting = True
    data_buffer = []
    status_label.config(text=f"Collecting for '{gesture_label}'...")
    threading.Thread(target=collect_data_thread, daemon=True).start()

def stop_collection():
    global collecting
    collecting = False
    time.sleep(1)
    if data_buffer:
        columns = [f"dist_{i}_{j}" for i, j in pairs] + ['label']
        df = pd.DataFrame(data_buffer, columns=columns)
        filename = f"{gesture_label}.csv"
        df.to_csv(filename, index=False)
        status_label.config(text=f"Saved {len(data_buffer)} samples to '{filename}'")
    else:
        status_label.config(text="No data collected.")

# GUI setup
app = tk.Tk()
app.title("Hand Gesture Collector")
app.geometry("400x200")

ttk.Label(app, text="Gesture Label:").pack(pady=10)
gesture_entry = ttk.Entry(app, width=30)
gesture_entry.pack()

ttk.Button(app, text="Start Collecting", command=start_collection).pack(pady=10)
ttk.Button(app, text="Stop & Save", command=stop_collection).pack(pady=5)
status_label = ttk.Label(app, text="Ready to collect gestures.")
status_label.pack(pady=10)

app.mainloop()
