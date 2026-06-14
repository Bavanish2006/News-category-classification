"""
train_models.py
Trains and compares multiple ML models for News Category Classification.
Saves the best model + vectorizer, a comparison plot, and a confusion matrix.
"""

import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, "data", "news_dataset.csv")
IMG_DIR = os.path.join(BASE, "images")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
    })
    trained_models[name] = model
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred))

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

results_df.to_csv(os.path.join(BASE, "model_comparison.csv"), index=False)

# Plot model comparison
plt.figure(figsize=(9, 5))
melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
plt.title("Model Comparison: Accuracy, Precision, Recall, F1-score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "model_comparison.png"), dpi=120)
plt.close()

# Best model -> confusion matrix
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
y_pred_best = best_model.predict(X_test_vec)

cm = confusion_matrix(y_test, y_pred_best, labels=sorted(y.unique()))
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png"), dpi=120)
plt.close()

# Save best model and vectorizer
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

# Save metrics json
with open(os.path.join(BASE, "metrics.json"), "w") as f:
    json.dump({
        "best_model": best_name,
        "results": results,
    }, f, indent=2)

print(f"\nBest model: {best_name} (saved to models/best_model.pkl)")
