AI SMS Spam Detector

A machine learning project that classifies SMS messages as Spam or Ham (Not Spam) using Natural Language Processing (NLP).

Project Overview

This project uses TF-IDF text vectorization and Logistic Regression to identify potentially unwanted SMS messages.

The model was trained and evaluated using the SMS Spam Collection dataset.

Model Performance

Metric| Score
Accuracy| 97.76%
Spam Precision| 90.79%
Spam Recall| 92.62%
Spam F1 Score| 91.69%

Evaluation was performed on a held-out test set of 1,115 messages.

Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- Streamlit
- Matplotlib

Project Structure

AI-Spam-Detector/
├── data/
│   └── SMSSpamCollection
├── models/
│   ├── spam_detector.pkl
│   └── confusion_matrix.png
├── train.py
├── predict.py
├── evaluate.py
├── app.py
├── requirements.txt
└── README.md

Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Navigate into the project:

cd AI-Spam-Detector

Create a virtual environment:

python -m venv .venv

Activate it on Windows:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Run the Project

Train the model:

python train.py

Evaluate the model:

python evaluate.py

Run the web application:

streamlit run app.py

Machine Learning Workflow

1. Load and clean the SMS dataset.
2. Convert text into numerical features using TF-IDF.
3. Train a Logistic Regression classifier.
4. Evaluate the model using classification metrics.
5. Save the trained model using Joblib.
6. Use Streamlit to interact with the model.

Limitations

- The model is trained on a particular SMS dataset.
- Performance on unseen, real-world messages may differ.
- It is an educational project and should not be treated as a guaranteed spam filter.

Author

Anurag Yadav

Computer Science and Machine Learning Enthusiast
