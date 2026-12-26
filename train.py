# ==========================================
# AI SPAM DETECTOR - MODEL TRAINING
# ==========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}"
    )

data = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Clean dataset
data = data.dropna()

data["label"] = (
    data["label"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"ham": 0, "spam": 1})
)

if data["label"].isna().any():
    raise ValueError("Dataset contains unknown labels.")

data["label"] = data["label"].astype(int)

print("Dataset loaded successfully!")
print("Total messages:", len(data))

# ==========================================
# 3. SEPARATE FEATURES AND LABELS
# ==========================================

X = data["message"]
y = data["label"]

# ==========================================
# 4. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# 5. CREATE MACHINE LEARNING MODEL
# ==========================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=2.0
        )
    )
])

# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\nTraining started...")

model.fit(X_train, y_train)

print("Training completed!")

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Ham", "Spam"]
    )
)

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham (Safe)", "Spam"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("AI Spam Detector - Confusion Matrix")
plt.tight_layout()

# Save confusion matrix
plt.savefig(
    MODEL_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved!")

plt.show()

plt.close()

# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    model,
    MODEL_DIR / "spam_detector.pkl"
)

print("\nYour AI model has been saved!")
print("Model location:", MODEL_DIR)

print("\nTRAINING PIPELINE COMPLETED SUCCESSFULLY!")