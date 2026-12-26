import joblib
from pathlib import Path

# Find the saved model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_detector.pkl"

# Load your trained AI
model = joblib.load(MODEL_PATH)

print("AI SPAM DETECTOR IS READY!")

while True:

    message = input("\nEnter a message (or type exit): ")

    if message.lower() == "exit":
        print("Goodbye!")
        break

    # Ask AI to classify the message
    prediction = model.predict([message])[0]

    probability = model.predict_proba([message])[0][1]

    if prediction == 1:
        print("RESULT: SPAM")
    else:
        print("RESULT: NOT SPAM")

    print("Spam probability:", round(probability * 100, 2), "%")