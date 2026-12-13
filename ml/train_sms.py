
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib


# 1. Create a sample dataset
data = {
    "message": [
        "Hi, how are you?",
        "Are you coming to college tomorrow?",
        "Please send me the assignment",
        "Let's meet at 5 PM",
        "Congratulations! You won a free prize",
        "Claim your cash reward now",
        "Click here to win money",
        "Get a free gift by clicking this link"
    ],
    "label": [
        0, 0, 0, 0,
        1, 1, 1, 1
    ]
}

df = pd.DataFrame(data)


# 2. Separate input and output
X = df["message"]
y = df["label"]


# 3. Create the ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])


# 4. Train the model
model.fit(X, y)


# 5. Make a sample prediction
message = ["Claim your free cash prize now"]

prediction = model.predict(message)[0]

if prediction == 1:
    print("Prediction: Spam")
else:
    print("Prediction: Ham")


# 6. Save the trained model
model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "sms_model.pkl")

print("Model saved successfully!")
