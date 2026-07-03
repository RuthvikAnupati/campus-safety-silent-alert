# compare_models.py
# ---------------------------------------------------------------
# Trains & compares: RF, SVM (RBF), kNN, DNN (MLP), CNN+LSTM (optional),
# and a Hybrid Stacking model.
# - Encodes labels (fixes MLP early_stopping isnan issue)
# - Handles NaN/inf via median imputation
# - Saves confusion matrices (raw + normalized) per model
# - Saves models, metrics CSV, and accuracy bar chart
# Expects multiple *.csv with a 'label' column in the CWD.
# ---------------------------------------------------------------

import glob, warnings, joblib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt

# =========================
# 0) Paths & helpers
# =========================
OUT_DIR = Path(".")  # change if you want outputs elsewhere
OUT_DIR.mkdir(parents=True, exist_ok=True)

def save_cm(y_true_dec, y_pred_dec, labels_order, prefix):
    """Save raw and normalized confusion matrices for decoded labels."""
    # Raw counts
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true_dec, y_pred_dec, labels=labels_order, xticks_rotation=45
    )
    plt.title(f"{prefix} — Confusion Matrix")
    plt.tight_layout()
    raw_path = OUT_DIR / f"cm_{prefix.lower().replace(' ', '_')}.png"
    plt.savefig(raw_path, dpi=150)
    plt.close()

    # Normalized (per true class)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true_dec, y_pred_dec, labels=labels_order, xticks_rotation=45, normalize="true"
    )
    plt.title(f"{prefix} — Confusion Matrix (Normalized)")
    plt.tight_layout()
    norm_path = OUT_DIR / f"cm_{prefix.lower().replace(' ', '_')}_norm.png"
    plt.savefig(norm_path, dpi=150)
    plt.close()

    print(f"Saved confusion matrices: {raw_path.name}, {norm_path.name}")

def evaluate_model(name, model, X_te, y_te_enc, results, label_encoder, save_as):
    """Common eval: metrics, report, model save, confusion matrices."""
    y_pred_enc = model.predict(X_te)
    acc = accuracy_score(y_te_enc, y_pred_enc)
    p, r, f1, _ = precision_recall_fscore_support(
        y_te_enc, y_pred_enc, average="weighted", zero_division=0
    )
    results.append({"Model": name, "Accuracy": acc, "Precision": p, "Recall": r, "F1": f1})

    # Decode for human-readable report + confusion matrices
    y_te_dec = label_encoder.inverse_transform(y_te_enc)
    y_pred_dec = label_encoder.inverse_transform(y_pred_enc)

    print(f"\n{name} — Accuracy: {acc:.4f}")
    print(classification_report(y_te_dec, y_pred_dec, zero_division=0))

    if save_as:
        joblib.dump(model, OUT_DIR / save_as)
        print(f"Saved: {save_as}")

    save_cm(y_te_dec, y_pred_dec, labels_order=list(label_encoder.classes_), prefix=name)

# =========================
# 1) Load & clean data
# =========================
files = glob.glob("*.csv")
if not files:
    raise FileNotFoundError("No CSV files found in the current directory.")

dfs = [pd.read_csv(f) for f in files]
df = pd.concat(dfs, ignore_index=True)

if "label" not in df.columns:
    raise ValueError("Expected a 'label' column in your CSVs.")

# Keep only numeric feature columns
X = df.drop(columns=["label"]).select_dtypes(include=[np.number]).copy()

# Replace inf with NaN, then impute median
X = X.replace([np.inf, -np.inf], np.nan)
imp = SimpleImputer(strategy="median")
X = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

# Labels -> to strings then LabelEncoder -> integers
y_raw = df["label"]
keep = y_raw.notna()
X, y_raw = X.loc[keep], y_raw.loc[keep]
y_str = y_raw.astype(str).str.strip()

if pd.Series(y_str).nunique() < 2:
    raise ValueError("Only one class found in labels. Need at least two classes to train.")

le = LabelEncoder()
y_enc = le.fit_transform(y_str)

# Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# =========================
# 2) Models: RF, SVM, kNN, DNN (MLP)
# =========================
results = []

rf = RandomForestClassifier(
    n_estimators=300, max_depth=None, n_jobs=-1, random_state=42
)
rf.fit(X_train, y_train)
evaluate_model("RandomForest", rf, X_test, y_test, results, le, "model_rf.joblib")

svm = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42))
])
svm.fit(X_train, y_train)
evaluate_model("SVM (RBF)", svm, X_test, y_test, results, le, "model_svm.joblib")

knn = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
knn.fit(X_train, y_train)
evaluate_model("kNN (k=5)", knn, X_test, y_test, results, le, "model_knn.joblib")

dnn = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        batch_size=64,
        max_iter=200,
        early_stopping=True,
        random_state=42
    ))
])
dnn.fit(X_train, y_train)
evaluate_model("DNN (MLPClassifier)", dnn, X_test, y_test, results, le, "model_dnn.joblib")

# =========================
# 3) CNN + LSTM (optional, requires TensorFlow/Keras)
# =========================
tf_available = True
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except Exception:
    tf_available = False
    print("\nTensorFlow/Keras not available — skipping CNN+LSTM.")

if tf_available:
    scaler_seq = StandardScaler()
    X_train_s = scaler_seq.fit_transform(X_train)
    X_test_s = scaler_seq.transform(X_test)

    # Shape for 1D conv/LSTM: (samples, timesteps=features, channels=1)
    X_train_seq = np.expand_dims(X_train_s, axis=-1)
    X_test_seq = np.expand_dims(X_test_s, axis=-1)

    num_classes = len(le.classes_)

    model = models.Sequential([
        layers.Input(shape=(X_train_seq.shape[1], 1)),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.LSTM(64),
        layers.Dense(64, activation="relu"),
        layers.Dense(1 if num_classes == 2 else num_classes,
                     activation="sigmoid" if num_classes == 2 else "softmax")
    ])

    loss = "binary_crossentropy" if num_classes == 2 else "sparse_categorical_crossentropy"
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    model.fit(X_train_seq, y_train, epochs=15, batch_size=64, validation_split=0.2, verbose=0)

    if num_classes == 2:
        y_prob = model.predict(X_test_seq, verbose=0).ravel()
        y_pred_enc = (y_prob >= 0.5).astype(int)
    else:
        y_rawp = model.predict(X_test_seq, verbose=0)
        y_pred_enc = np.argmax(y_rawp, axis=1)

    # Metrics + report + CMs (decode)
    acc = accuracy_score(y_test, y_pred_enc)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred_enc, average="weighted", zero_division=0
    )
    results.append({"Model": "CNN+LSTM", "Accuracy": acc, "Precision": p, "Recall": r, "F1": f1})

    y_test_dec = le.inverse_transform(y_test)
    y_pred_dec = le.inverse_transform(y_pred_enc)

    print(f"\nCNN+LSTM — Accuracy: {acc:.4f}")
    print(classification_report(y_test_dec, y_pred_dec, zero_division=0))

    model.save(OUT_DIR / "model_cnn_lstm.h5")
    joblib.dump(scaler_seq, OUT_DIR / "scaler_seq.joblib")
    print("Saved: model_cnn_lstm.h5, scaler_seq.joblib")

    save_cm(y_test_dec, y_pred_dec, labels_order=list(le.classes_), prefix="CNN+LSTM")

# =========================
# 4) Hybrid (Stacking RF+SVM+kNN+DNN)
# =========================
stack = StackingClassifier(
    estimators=[
        ("rf", rf),
        ("svm", svm),
        ("knn", knn),
        ("dnn", dnn),
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    stack_method="predict_proba",
    n_jobs=-1
)
stack.fit(X_train, y_train)
evaluate_model("Hybrid (RF+SVM+kNN+DNN)", stack, X_test, y_test, results, le, "model_hybrid_stack.joblib")

# =========================
# 5) Results table + chart + artifacts
# =========================
res_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Summary ===")
print(res_df)

res_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
print("Saved metrics: model_comparison.csv")

plt.figure(figsize=(8, 5))
plt.bar(res_df["Model"], res_df["Accuracy"])
plt.title("Model Comparison (Accuracy)")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUT_DIR / "model_comparison.png", dpi=150)
plt.show()
print("Saved chart: model_comparison.png")

# Save preprocessing artifacts for reuse in deployment/inference
joblib.dump(imp, OUT_DIR / "imputer_median.joblib")
joblib.dump(le, OUT_DIR / "label_encoder.joblib")
print("Saved: imputer_median.joblib, label_encoder.joblib")
