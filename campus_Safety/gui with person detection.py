import customtkinter as ctk
import threading
import time
import glob
import cv2
import pandas as pd
import numpy as np
from math import sqrt
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mediapipe as mp
from PIL import Image, ImageTk
from email.message import EmailMessage
import smtplib
import ssl
import datetime
import os

# NEW: YOLO import
from ultralytics import YOLO

# ========= SETTINGS ==========
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.geometry("800x800")
app.title("🖐️Silent Alert: Innovating Campus Safety through Smart Sign Recognition")

# ========= GLOBAL VARIABLES ==========
pairs = [(0, i) for i in range(1, 21)]
mp_hands = mp.solutions.hands
clf = None
running = False
collecting = False
data_buffer = []
gesture_label = "unknown"
video_label_predict = None
video_label_collect = None

EMERGENCY_GESTURES = ["ragging", "help", "emergency", "fight"]

# NEW: YOLO model (person detection). Use yolov8n for speed; swap if you want higher accuracy.
try:
    yolo_model = YOLO("yolov8n.pt")
except Exception as e:
    yolo_model = None
    print("⚠️ YOLO model failed to load:", e)

# ========= EMAIL FUNCTION ==========
def send_email_with_snapshot(frame, detected_label="Unknown"):
    try:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"emergency_snapshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)

        msg = EmailMessage()
        msg["Subject"] = f"🚨 Emergency Gesture Detected: {detected_label}"
        msg["From"] = "pandukmr999@gmail.com"  # Replace with your sender
        msg["To"] = "pandukmr999@gmail.com"    # Replace with receiver
        msg.set_content(f"An emergency gesture has been detected.\n\n"
                        f"Detected Gesture: {detected_label}\n"
                        f"Timestamp: {timestamp}\n\n"
                        "Please check the attached snapshot.")

        with open(filename, "rb") as f:
            file_data = f.read()
            msg.add_attachment(file_data, maintype="image", subtype="jpeg", filename=filename)

        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as smtp:
            smtp.login("pandukmr999@gmail.com", "ovpg wyyp qmuw sbjr")  # Replace with app password
            smtp.send_message(msg)
            print("📧 Emergency snapshot sent to pandukmr999@gmail.com")

        os.remove(filename)
    except Exception as e:
        print("❌ Failed to send email:", e)

# ========= HELPERS ==========
def compute_distances(landmarks):
    distances = []
    for i, j in pairs:
        xi, yi, zi = landmarks[i].x, landmarks[i].y, landmarks[i].z
        xj, yj, zj = landmarks[j].x, landmarks[j].y, landmarks[j].z
        d = sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
        distances.append(d)
    return np.array(distances).reshape(1, -1)

# NEW: Person detection via YOLO (class 0). Draws boxes + labels on the frame.
def detect_and_draw_persons(frame, conf_thres=0.5):
    if yolo_model is None:
        return 0
    results = yolo_model(frame, conf=conf_thres, verbose=False)
    count = 0
    for res in results:
        if not hasattr(res, "boxes") or res.boxes is None:
            continue
        for box in res.boxes:
            cls_id = int(box.cls)
            if cls_id != 0:  # 0 == 'person' in COCO
                continue
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(frame, f"person {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            count += 1
    if count > 0:
        cv2.putText(frame, f"Persons: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    return count

# ========= DATA COLLECTION THREAD ==========
def collect_data_thread():
    global data_buffer, collecting
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
        while collecting:
            ret, frame = cap.read()
            if not ret:
                continue

            detect_and_draw_persons(frame, conf_thres=0.5)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0]
                distances = [*compute_distances(landmarks.landmark)[0], gesture_label]
                data_buffer.append(distances)

                h, w, _ = frame.shape
                for lm in landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label_collect.imgtk = imgtk
            video_label_collect.configure(image=imgtk)

    cap.release()

def start_collection():
    global collecting, gesture_label, data_buffer
    gesture_label = gesture_entry.get().strip()
    if not gesture_label:
        status_collector.set("Please enter a gesture label.")
        return
    collecting = True
    data_buffer = []
    status_collector.set(f"Collecting '{gesture_label}'...")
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
        status_collector.set(f"Saved {len(data_buffer)} samples to '{filename}'")
    else:
        status_collector.set("No data collected.")

# ========= TRAINING ==========
def train_model():
    global clf
    files = glob.glob("*.csv")
    if not files:
        status_trainer.set("No CSV files found.")
        return
    dataframes = [pd.read_csv(f) for f in files]
    df = pd.concat(dataframes, ignore_index=True)
    X = df.drop(columns=['label'])
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    joblib.dump(clf, "gesture_model.pkl")
    status_trainer.set(f"Model trained. Accuracy: {acc:.2f}")

# ========= LIVE PREDICTION THREAD ==========
def predict_gesture_thread():
    global running, clf
    if clf is None:
        try:
            clf = joblib.load("gesture_model.pkl")
        except:
            status_predictor.set("Model not found. Train it first.")
            return

    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while running:
            ret, frame = cap.read()
            if not ret:
                continue

            detect_and_draw_persons(frame, conf_thres=0.5)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            label = "Detecting..."
            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0]
                features = compute_distances(landmarks.landmark)
                probs = clf.predict_proba(features)[0]
                pred = clf.classes_[np.argmax(probs)]
                conf = np.max(probs)

                if conf > 0.9:
                    label = f"{pred} ({conf:.2f})"
                    if pred.lower() in EMERGENCY_GESTURES:
                        send_email_with_snapshot(frame, detected_label=pred)
                else:
                    label = "Unknown"

                h, w, _ = frame.shape
                for lm in landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

                status_predictor.set(f"Detected: {label}")
            else:
                status_predictor.set("No hand detected.")

            cv2.putText(frame, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0) if 'Unknown' not in label else (0, 0, 255), 2)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label_predict.imgtk = imgtk
            video_label_predict.configure(image=imgtk)

    cap.release()
    status_predictor.set("Stopped.")

def start_prediction():
    global running
    running = True
    status_predictor.set("Starting...")
    threading.Thread(target=predict_gesture_thread, daemon=True).start()

def stop_prediction():
    global running
    running = False
    status_predictor.set("Stopping...")

# ========= UI VARIABLES ==========
status_collector = ctk.StringVar(value="Ready to collect.")
status_predictor = ctk.StringVar(value="Prediction Ready.")
status_trainer = ctk.StringVar(value="Waiting to train...")

# ========= UI DESIGN ==========
tabview = ctk.CTkTabview(app, width=780, height=760, corner_radius=15)
tabview.pack(padx=10, pady=10)

tabview.add("📦 Collect Gestures")
tabview.add("🧠 Train Model")
tabview.add("🔍 Live Prediction")

tab1 = tabview.tab("📦 Collect Gestures")
ctk.CTkLabel(tab1, text="Gesture Label:", font=("Segoe UI", 18)).pack(pady=10)
gesture_entry = ctk.CTkEntry(tab1, width=300, font=("Segoe UI", 16))
gesture_entry.pack(pady=5)
ctk.CTkButton(tab1, text="Start Collecting", command=start_collection).pack(pady=10)
ctk.CTkButton(tab1, text="Stop & Save", command=stop_collection).pack(pady=5)
ctk.CTkLabel(tab1, textvariable=status_collector, text_color="cyan", font=("Segoe UI", 14)).pack(pady=10)
video_label_collect = ctk.CTkLabel(tab1, text="Collecting Feed")
video_label_collect.pack(pady=10)

tab2 = tabview.tab("🧠 Train Model")
ctk.CTkButton(tab2, text="Train Gesture Model", command=train_model).pack(pady=40)
ctk.CTkLabel(tab2, textvariable=status_trainer, text_color="lightgreen", font=("Segoe UI", 14)).pack(pady=10)

tab3 = tabview.tab("🔍 Live Prediction")
ctk.CTkButton(tab3, text="Start Prediction", command=start_prediction).pack(pady=20)
ctk.CTkButton(tab3, text="Stop Prediction", command=stop_prediction).pack(pady=10)
ctk.CTkLabel(tab3, textvariable=status_predictor, text_color="orange", font=("Segoe UI", 14)).pack(pady=10)
video_label_predict = ctk.CTkLabel(tab3, text="Prediction Feed")
video_label_predict.pack(pady=10)

app.mainloop()
