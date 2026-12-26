import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"
MODEL_PATH = BASE_DIR / "models" / "spam_detector.pkl"

# Load dataset
data = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

data = data.dropna()
data["label"] = data["label"].str.lower().map({
    "ham": 0,
    "spam": 1
})

X = data["message"]
y = data["label"]

# Use the same test split as training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load(MODEL_PATH)

# Predictions
predictions = model.predict(X_test)

print("\n===== MODEL EVALUATION =====")

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    predictions,
    target_names=["Ham", "Spam"]
))