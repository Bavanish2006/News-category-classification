# 📰 News Category Classification

A machine learning project that classifies news articles into one of six
categories — **Business, Sports, Technology, Entertainment, Politics, and
Health** — based on the article text, using classic NLP feature extraction
(TF-IDF) and multiple classification algorithms.

---

## 1. Problem Statement

News portals and aggregators receive a huge volume of articles every day and
need to automatically tag/route them into the right section (Business,
Sports, Tech, etc.) for readers to browse efficiently. Manually categorizing
this content does not scale.

**Goal:** Build a text classification model that takes the raw text of a
news article as input and predicts its category, so that news platforms can
automate content tagging, improve search/recommendation, and reduce manual
editorial effort.

This is framed as a **multi-class text classification** problem with 6
classes: `business`, `sports`, `technology`, `entertainment`, `politics`,
`health`.

---

## 2. Dataset

- **File:** [`data/news_dataset.csv`](data/news_dataset.csv)
- **Size:** 3,000 articles (500 per category, balanced)
- **Columns:**
  - `text` – the news article content
  - `category` – the target label (`business`, `sports`, `technology`, `entertainment`, `politics`, `health`)

> **Note:** This dataset was synthetically generated (see
> [`src/generate_dataset.py`](src/generate_dataset.py)) using
> category-specific vocabulary, entities, and sentence templates, with ~15%
> cross-category and generic "noise" sentences mixed in to mimic the
> overlap and ambiguity found in real news text. This keeps the project
> fully self-contained and reproducible without external downloads.
>
> To use a **real-world dataset** instead, this pipeline is drop-in
> compatible with popular public datasets such as:
> - [BBC News Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category)
> - [AG News Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
> - [News Category Dataset (HuffPost, Kaggle)](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
>
> Simply replace `data/news_dataset.csv` with a CSV containing `text` and
> `category` columns and re-run the pipeline.

---

## 3. Exploratory Data Analysis (EDA)

EDA was performed in [`src/eda.py`](src/eda.py). Plots are saved in the
[`images/`](images/) folder.

### Class Distribution
Balanced dataset across all 6 categories (500 articles each).

![Class Distribution](images/class_distribution.png)

### Article Word-Count Distribution
Most articles fall between 40–90 words.

![Text Length Distribution](images/text_length_distribution.png)

### Average Word Count per Category
![Average Length per Category](images/avg_length_per_category.png)

### Top Words per Category
Most frequent (non-stopword) terms for each category, highlighting
category-specific vocabulary (e.g. "stock"/"market" for business,
"team"/"championship" for sports).

![Top Words per Category](images/top_words_per_category.png)

---

## 4. Methodology / Pipeline

1. **Text Vectorization:** `TfidfVectorizer` (unigrams + bigrams, top 5,000
   features, English stopwords removed) — see [`src/train_models.py`](src/train_models.py)
2. **Train/Test Split:** 80% train / 20% test, stratified by category
3. **Models trained & compared:**
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear SVM (`LinearSVC`)
   - Random Forest
4. **Evaluation metrics:** Accuracy, Precision, Recall, F1-score (weighted)
5. **Best model** saved to [`models/best_model.pkl`](models/) along with the
   fitted TF-IDF vectorizer ([`models/tfidf_vectorizer.pkl`](models/))

---

## 5. Model Comparison & Accuracy Metrics

| Model                    | Accuracy | Precision | Recall | F1-score |
|--------------------------|----------|-----------|--------|----------|
| **Logistic Regression**  | **0.9583** | **0.9585** | **0.9583** | **0.9583** |
| Multinomial Naive Bayes  | 0.9517   | 0.9520    | 0.9517 | 0.9516   |
| Linear SVM               | 0.9500   | 0.9503    | 0.9500 | 0.9499   |
| Random Forest            | 0.9317   | 0.9321    | 0.9317 | 0.9317   |

> Full results are also saved in [`model_comparison.csv`](model_comparison.csv)
> and [`metrics.json`](metrics.json).

![Model Comparison](images/model_comparison.png)

### Confusion Matrix (Best Model — Logistic Regression)

![Confusion Matrix](images/confusion_matrix.png)

**Best Model:** Logistic Regression achieved the highest accuracy (95.8%)
and was selected as the final model. It generalizes well across all six
categories with only minor confusion between semantically related classes
(e.g. business/technology, politics/business) — which matches real-world
ambiguity in news content.

---

## 6. Project Structure

```
news-classification/
├── data/
│   └── news_dataset.csv          # Dataset (text, category)
├── images/                        # EDA & evaluation plots
│   ├── class_distribution.png
│   ├── text_length_distribution.png
│   ├── avg_length_per_category.png
│   ├── top_words_per_category.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
├── models/
│   ├── best_model.pkl             # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl       # Fitted TF-IDF vectorizer
├── src/
│   ├── generate_dataset.py        # Dataset generation script
│   ├── eda.py                     # EDA + plot generation
│   ├── train_models.py            # Train, compare & save models
│   └── predict.py                 # CLI inference script
├── model_comparison.csv
├── metrics.json
├── requirements.txt
└── README.md
```

---

## 7. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the dataset
python src/generate_dataset.py

# 3. Run EDA (generates plots in images/)
python src/eda.py

# 4. Train & compare models (saves best model in models/)
python src/train_models.py

# 5. Predict the category of a new article
python src/predict.py "Apple unveiled its newest iPhone with an upgraded AI chip."
```

---

## 8. Future Improvements

- **Use real-world data** (e.g., BBC News, AG News, HuffPost datasets) for
  production-grade generalization beyond synthetic text.
- **Deep learning models:** Fine-tune transformer-based models (BERT,
  DistilBERT, RoBERTa) for higher accuracy on nuanced/ambiguous articles.
- **Hyperparameter tuning:** Use `GridSearchCV`/`Optuna` to tune TF-IDF
  parameters (n-gram range, max_features) and model hyperparameters.
- **Word embeddings:** Compare TF-IDF against Word2Vec/GloVe/FastText
  embeddings for richer semantic representation.
- **Multi-label support:** Extend to articles that belong to multiple
  categories simultaneously.
- **Explainability:** Add SHAP/LIME to explain which words drove each
  prediction.
- **Deployment:** Wrap the model in a Flask/FastAPI service or Streamlit app
  for live predictions, and containerize with Docker.
- **Class imbalance handling:** Test with real, imbalanced datasets using
  techniques like class weighting or SMOTE.
- **Continuous learning:** Set up a pipeline to retrain periodically on new
  incoming articles to handle topic/vocabulary drift over time.

---

## 9. License

This project is released under the [MIT License](LICENSE).
