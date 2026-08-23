import pandas as pd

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


# =====================================================
# 1. LOAD DATASET
# =====================================================

df = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1"
)


# =====================================================
# 2. COMBINE MESSAGE COLUMNS
# =====================================================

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


# =====================================================
# 3. REMOVE UNNECESSARY COLUMNS
# =====================================================

df = df.drop(
    columns=["v2"] + extra_cols
)


# =====================================================
# 4. RENAME COLUMN
# =====================================================

df = df.rename(
    columns={
        "v1": "label"
    }
)


# =====================================================
# 5. REMOVE DUPLICATES
# =====================================================

df = df.drop_duplicates()


# =====================================================
# 6. CONVERT LABELS
# =====================================================

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# =====================================================
# 7. DATASET STATISTICS
# =====================================================

total_messages = len(df)

spam_messages = (df["label"] == 1).sum()

ham_messages = (df["label"] == 0).sum()


print("\n==============================")
print("       DATASET STATISTICS")
print("==============================")

print("Total Messages :", total_messages)
print("Spam Messages  :", spam_messages)
print("Ham Messages   :", ham_messages)


# =====================================================
# 8. INPUT AND TARGET
# =====================================================

X = df["message"]

y = df["label"]


# =====================================================
# 9. TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =====================================================
# 10. TF-IDF
# =====================================================

tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000
)


X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)


# =====================================================
# 11. LINEAR SVM
# =====================================================

model = LinearSVC()

model.fit(
    X_train_tfidf,
    y_train
)


# =====================================================
# 12. PREDICTION
# =====================================================

y_pred = model.predict(
    X_test_tfidf
)


# =====================================================
# 13. METRICS
# =====================================================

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


# =====================================================
# 14. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


tn, fp, fn, tp = cm.ravel()


# =====================================================
# 15. PRINT RESULTS
# =====================================================

print("\n==============================")
print("       MODEL PERFORMANCE")
print("==============================")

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


print("\n==============================")
print("       CONFUSION MATRIX")
print("==============================")

print(cm)


print("\nTrue Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)


print("\n==============================")