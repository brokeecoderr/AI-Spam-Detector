import streamlit as st
import joblib
from pathlib import Path
from datetime import datetime

# Load model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_detector.pkl"
model = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3, p, label {
    color: white;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 10px;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
    background: #1e293b;
    border: 1px solid #475569;
}

.result-title {
    font-size: 27px;
    font-weight: bold;
}

.result-confidence {
    font-size: 20px;
    margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("🛡️ AI Spam Detector")
st.caption("Machine Learning Powered SMS Classification")

st.divider()

# Statistics
total = len(st.session_state.history)

spam_count = sum(
    item["result"] == "SPAM"
    for item in st.session_state.history
)

col1, col2, col3 = st.columns(3)

col1.metric("Messages Checked", total)
col2.metric("Spam Detected", spam_count)
col3.metric("Safe Messages", total - spam_count)

st.divider()

# Input
st.subheader("🔍 Check Your Message")

message = st.text_area(
    "Enter your SMS message",
    placeholder="Paste your SMS message here...",
    height=130
)

if st.button("Analyze Message", use_container_width=True):

    if message.strip():

        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]

        # Get correct probability using model classes
        class_index = list(model.classes_).index(prediction)

        confidence = probabilities[class_index]

        if prediction == 1:
            result = "SPAM"
            color = "#ef4444"
            icon = "🚨"
            description = "This message has been classified as spam."
        else:
            result = "SAFE"
            color = "#22c55e"
            icon = "✅"
            description = "This message appears to be safe."

        st.session_state.history.insert(0, {
            "message": message,
            "result": result,
            "confidence": confidence * 100,
            "time": datetime.now().strftime("%H:%M:%S")
        })

        # Result card
        st.markdown(f"""
        <div class="result-card"
             style="border-left: 7px solid {color};">
            <div class="result-title" style="color:{color};">
                {icon} {result} DETECTED
            </div>
            <p>{description}</p>
            <div class="result-confidence">
                Model Confidence: {confidence * 100:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(confidence))

        st.caption(
            "Confidence represents the model's estimated "
            "probability for its prediction, not a guarantee."
        )

        if confidence < 0.65:
            st.warning(
                "The model is relatively uncertain about this prediction."
            )

    else:
        st.warning("Please enter a message first.")

# History
st.divider()
st.subheader("📊 Prediction History")

if st.session_state.history:

    for item in st.session_state.history:

        with st.expander(
            f"{item['result']} — {item['time']}"
        ):
            st.write("Message:", item["message"])
            st.write(
                "Confidence:",
                f"{item['confidence']:.2f}%"
            )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No messages checked yet.")

st.divider()

st.caption(
    "Built with Python | NumPy | Pandas | Scikit-learn | Streamlit"
)