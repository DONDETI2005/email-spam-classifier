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
    confusion_matrix
)


# =========================================================
# 1. LOAD DATASET
# =========================================================

df = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1"
)

print("\nDataset Loaded Successfully")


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
# 3. REMOVE UNNECESSARY COLUMNS
# =========================================================

df = df.drop(
    columns=["v2"] + extra_cols
)


# =========================================================
# 4. RENAME LABEL
# =========================================================

df = df.rename(
    columns={
        "v1": "label"
    }
)


# =========================================================
# 5. REMOVE DUPLICATES
# =========================================================

df = df.drop_duplicates()

print("Duplicate rows removed")


# =========================================================
# 6. CONVERT LABELS
# =========================================================

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# =========================================================
# 7. INPUT AND TARGET
# =========================================================

X = df["message"]

y = df["label"]


# =========================================================
# 8. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# =========================================================
# 9. TF-IDF
# =========================================================

tfidf = TfidfVectorizer(

    lowercase=True,

    stop_words="english",

    ngram_range=(1, 2),

    max_features=5000
)


X_train_tfidf = tfidf.fit_transform(
    X_train
)

X_test_tfidf = tfidf.transform(
    X_test
)


print(
    "\nTF-IDF vectorization completed"
)

print(
    "Number of features:",
    X_train_tfidf.shape[1]
)


# =========================================================
# 10. CREATE MODEL
# =========================================================

model = LinearSVC()


# =========================================================
# 11. TRAIN MODEL
# =========================================================

model.fit(
    X_train_tfidf,
    y_train
)


print(
    "\nLinear SVM training completed"
)


# =========================================================
# 12. PREDICTIONS
# =========================================================

y_pred = model.predict(
    X_test_tfidf
)


# =========================================================
# 13. METRICS
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)


# =========================================================
# 14. CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


tn, fp, fn, tp = cm.ravel()


# =========================================================
# 15. DISPLAY RESULTS
# =========================================================

print("\n")
print("=" * 50)

print("       SPAM DETECTION MODEL")

print("=" * 50)


print(
    f"\nAccuracy  : {accuracy:.4f}"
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


print("\nConfusion Matrix:")

print(cm)


print(
    "\nTrue Negative :",
    tn
)

print(
    "False Positive:",
    fp
)

print(
    "False Negative:",
    fn
)

print(
    "True Positive :",
    tp
)


# =========================================================
# 16. SAVE MODEL
# =========================================================

joblib.dump(
    model,
    "models/spam_classifier.pkl"
)


# =========================================================
# 17. SAVE TF-IDF
# =========================================================

joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.pkl"
)


# =========================================================
# 18. SAVE METRICS
# =========================================================

metrics = {

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "True Negative": tn,

    "False Positive": fp,

    "False Negative": fn,

    "True Positive": tp

}


metrics_df = pd.DataFrame(
    [metrics]
)


metrics_df.to_csv(
    "models/model_metrics.csv",
    index=False
)


print("\nModel metrics saved!")


print("\nModel and TF-IDF saved successfully!")