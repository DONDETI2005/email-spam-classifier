import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# 1. LOAD DATASET
# =========================================================

df = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1"
)


# =========================================================
# 2. COMBINE MESSAGE COLUMNS
# =========================================================

extra_cols = [
    "Unnamed: 2",
    "Unnamed: 3",
    "Unnamed: 4"
]

df["message"] = (
    df[["v2"] + extra_cols]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
    .str.strip()
)


# =========================================================
# 3. KEEP REQUIRED COLUMNS
# =========================================================

df = df[
    ["v1", "message"]
]

df = df.rename(
    columns={
        "v1": "label"
    }
)


# =========================================================
# 4. REMOVE DUPLICATES
# =========================================================

df = df.drop_duplicates()


# =========================================================
# 5. CONVERT LABELS
# =========================================================

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# =========================================================
# 6. FEATURES AND TARGET
# =========================================================

X = df["message"]

y = df["label"]


# =========================================================
# 7. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


# =========================================================
# 8. FINAL TF-IDF
# =========================================================
#
# Use the configuration that achieved the best F1 score
# in optimize_model.py.
#
# Change these values if your optimization output
# selected a different configuration.
#

tfidf = TfidfVectorizer(

    ngram_range=(1, 2),

    min_df=3

)


# =========================================================
# 9. TRANSFORM TEXT
# =========================================================

X_train_tfidf = tfidf.fit_transform(
    X_train
)

X_test_tfidf = tfidf.transform(
    X_test
)


# =========================================================
# 10. CREATE FINAL MODEL
# =========================================================

model = LinearSVC()


# =========================================================
# 11. TRAIN FINAL MODEL
# =========================================================

print("\nTraining final Linear SVM...")

model.fit(
    X_train_tfidf,
    y_train
)


# =========================================================
# 12. PREDICT TEST DATA
# =========================================================

y_pred = model.predict(
    X_test_tfidf
)


# =========================================================
# 13. CALCULATE METRICS
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# =========================================================
# 14. DISPLAY CLASSIFICATION REPORT
# =========================================================

print("\n")
print("=" * 70)

print("FINAL MODEL PERFORMANCE")

print("=" * 70)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "HAM",
            "SPAM"
        ]
    )
)


# =========================================================
# 15. CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("Confusion Matrix:")

print(cm)


# =========================================================
# 16. DISPLAY MAIN METRICS
# =========================================================

print("\n")

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)


# =========================================================
# 17. SAVE FINAL MODEL
# =========================================================

joblib.dump(
    model,
    "models/final_spam_classifier.pkl"
)


# =========================================================
# 18. SAVE FINAL TF-IDF
# =========================================================

joblib.dump(
    tfidf,
    "models/final_tfidf_vectorizer.pkl"
)


# =========================================================
# 19. SAVE FINAL METRICS
# =========================================================

metrics = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Score": [
        accuracy,
        precision,
        recall,
        f1
    ]

})


metrics.to_csv(
    "models/final_model_metrics.csv",
    index=False
)


# =========================================================
# 20. FINISHED
# =========================================================

print("\n")

print("=" * 70)

print("FINAL MODEL SAVED SUCCESSFULLY")

print("=" * 70)

print(
    "Model     : models/final_spam_classifier.pkl"
)

print(
    "TF-IDF    : models/final_tfidf_vectorizer.pkl"
)

print(
    "Metrics   : models/final_model_metrics.csv"
)