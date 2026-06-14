"""
predict.py
Load the saved model + vectorizer and classify new news text.

Usage:
    python predict.py "Your news headline or article text here"
"""

import sys
import os
import joblib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "models")

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))


def predict(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return pred


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
    else:
        input_text = input("Enter a news article/headline: ")

    category = predict(input_text)
    print(f"Predicted category: {category}")
