# Silent Alert: Smart Sign Recognition & Campus Safety System

[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10-blue.svg)](https://www.python.org/)
[![AI Models](https://img.shields.io/badge/models-YOLOv8%20%7C%20MediaPipe-green.svg)](#)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](#)

**Silent Alert** is an automated, real-time computer vision and machine learning safety system designed for educational institutions, hostels, and workplaces. By utilizing standard security camera feeds, the system detects human presence, tracks hand coordinates, classifies specific hand shapes as distress gestures, and silently dispatches email alerts to security desks with snapshot evidence.

---

## 🚀 Key Features

* **Dual-Inference Pipeline**: Runs human object detection (**YOLOv8 Nano**) and hand keypoint estimation (**MediaPipe Hands**) concurrently on a standard CPU.
* **Scale & Translation Invariance**: Normalizes hand joint coordinates into relative Euclidean distance vectors measured from the wrist, ensuring gesture accuracy regardless of hand size or camera distance.
* **Context-Aware Person Counter**: Counts surrounding individuals to verify the severity of the situation (e.g., group harassment or physical fights).
* **Asynchronous Email Alerts**: Decouples the SMTP SSL email dispatcher into a background daemon thread, keeping the camera feed responsive at **30 FPS**.
* **Modern GUI Dashboard**: Features a dark-themed control center built with **CustomTkinter** containing panels for data collection, model training, and live predictions.

---

## ⚙️ System Architecture

```mermaid
graph TD
    Frame[Camera Video Frame] --> Preprocess[Convert BGR to RGB]
    Preprocess --> YOLO[YOLOv8 Person Detection]
    Preprocess --> MediaPipe[MediaPipe Hand Tracker]
    
    YOLO --> DetectPerson[Filter Class ID 0 & Count Persons]
    MediaPipe --> Keypoints{Hand Joints Detected?}
    
    Keypoints -- No --> Overlay[Draw HUD overlays on screen]
    Keypoints -- Yes --> Distance[Calculate Joint-to-Wrist Distance Vector]
    
    Distance --> Classifier[Predict Gesture using Random Forest]
    Classifier --> Verify{Confidence > 90% & Class is Emergency?}
    
    Verify -- Yes --> AlertThread[Spawn Asynchronous Background Alert Thread]
    Verify -- No --> OverlayLabel[Draw gesture label on screen]
    
    AlertThread --> TempJPEG[Save frame to disk as temporary JPEG]
    TempJPEG --> SMTP[Secure SMTP SSL login & dispatch email]
    SMTP --> Cleanup[Delete temporary JPEG from disk]
    
    DrawBox[Draw Bounding Boxes & Person Count]
    DetectPerson --> DrawBox
    
    DrawBox --> Merge[Merge Overlays onto Feed]
    OverlayLabel --> Merge
    Overlay --> Merge
    Cleanup --> Merge
    Merge --> Output[Display Dashboard Frame in GUI Feed]
```

---

## 📂 Project Structure

* `gui with person detection.py`: Primary production GUI dashboard running YOLOv8, MediaPipe, and background alerting.
* `GUI.py`: Baseline dashboard layout without the YOLOv8 person detector.
* `train_gesture_model.py`: Advanced training script comparing Random Forest, SVM, k-NN, MLP, and Stacking Classifiers.
* `live_gesture_predictor.py`: Lightweight standalone script for running and testing gesture predictions.
* `gesture_data_collector_gui.py`: Data collection utility that records relative joint distances and writes them to CSV files.
* `[emergency/help/ragging].csv`: Tabular joint-distance datasets.

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.8, 3.9, or 3.10
* Connected Webcam

### 1. Clone the Repository
```bash
git clone https://github.com/RuthvikAnupati/campus-safety-silent-alert.git
cd campus-safety-silent-alert
```

### 2. Set Up a Virtual Environment
```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install customtkinter opencv-python pandas numpy ultralytics mediapipe scikit-learn joblib pillow tensorflow
```

### 4. Run the Application
```bash
python "campus_Safety/gui with person detection.py"
```
*(Note: The system will automatically download the YOLOv8 weights file `yolov8n.pt` to the workspace directory during the first execution.)*

---

## 🧠 Model Training Configuration

The system uses a **Stacking Classifier** with a **Logistic Regression** meta-learner to combine prediction probabilities from multiple models. Joint coordinate features are normalized as relative Euclidean distances from the wrist:

$$d_{0,j} = \sqrt{(x_0 - x_j)^2 + (y_0 - y_j)^2 + (z_0 - z_j)^2}$$

To train the gesture model on your custom datasets:
1. Run `train_gesture_model.py`.
2. The script processes the datasets, handles missing values using median imputation, and trains the models.
3. The best-performing model is exported as `gesture_model.pkl`.

---

## 📧 Email Alert Setup
The alerting system uses Google App Passwords for secure Gmail integrations:
1. Enable **2-Step Verification** on the sender Gmail account.
2. Generate an **App Password** in your Google Account Security settings.
3. Paste the generated 16-character code into the email configuration variables in `gui with person detection.py`.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
