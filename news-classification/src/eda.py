"""
eda.py
Exploratory Data Analysis for the News Category Classification dataset.
Generates and saves plots to the images/ directory.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

sns.set_theme(style="whitegrid")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, "data", "news_dataset.csv")
IMG_DIR = os.path.join(BASE, "images")
os.makedirs(IMG_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(df.head())
print(df["category"].value_counts())

# 1. Class distribution
plt.figure(figsize=(8, 5))
order = df["category"].value_counts().index
sns.countplot(data=df, x="category", order=order, palette="viridis")
plt.title("Distribution of News Categories")
plt.xlabel("Category")
plt.ylabel("Number of Articles")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "class_distribution.png"), dpi=120)
plt.close()

# 2. Text length distribution
df["text_length"] = df["text"].apply(lambda x: len(x.split()))

plt.figure(figsize=(8, 5))
sns.histplot(df["text_length"], bins=20, kde=True, color="steelblue")
plt.title("Distribution of Article Word Counts")
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "text_length_distribution.png"), dpi=120)
plt.close()

# 3. Average text length per category
plt.figure(figsize=(8, 5))
avg_len = df.groupby("category")["text_length"].mean().sort_values(ascending=False)
sns.barplot(x=avg_len.index, y=avg_len.values, palette="mako")
plt.title("Average Word Count per Category")
plt.xlabel("Category")
plt.ylabel("Average Word Count")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "avg_length_per_category.png"), dpi=120)
plt.close()

# 4. Top words per category (simple frequency, stopwords removed)
STOPWORDS = set("""
the a an and or but if while is are was were be been being to of in on for with
as by at from this that these those it its his her their our your my we you they
he she i not no after during ahead amid according according to following
""".split())


def top_words(text_series, n=10):
    words = []
    for text in text_series:
        tokens = re.findall(r"[a-zA-Z']+", text.lower())
        words.extend([t for t in tokens if t not in STOPWORDS and len(t) > 2])
    return Counter(words).most_common(n)


fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for ax, category in zip(axes, df["category"].unique()):
    subset = df[df["category"] == category]["text"]
    common = top_words(subset, 8)
    words, counts = zip(*common)
    sns.barplot(x=list(counts), y=list(words), ax=ax, palette="rocket")
    ax.set_title(f"Top words: {category}")
    ax.set_xlabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "top_words_per_category.png"), dpi=120)
plt.close()

print("EDA complete. Plots saved to:", IMG_DIR)
