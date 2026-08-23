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
# 7. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


# =========================================================
# 8. TF-IDF
# =========================================================

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(
    X_train
)

X_test_tfidf = tfidf.transform(
    X_test
)


# =========================================================
# 9. CREATE LINEAR SVM
# =========================================================

model = LinearSVC()


# =========================================================
# 10. TRAIN MODEL
# =========================================================

print("\nTraining Linear SVM...")

model.fit(
    X_train_tfidf,
    y_train
)


# =========================================================
# 11. PREDICTION
# =========================================================

y_pred = model.predict(
    X_test_tfidf
)


# =========================================================
# 12. CALCULATE METRICS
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
# 13. CONFUSION MATRIX
# =========================================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred
).ravel()


# =========================================================
# 14. DISPLAY RESULTS
# =========================================================

print("\n")
print("=" * 60)

print("LINEAR SVM MODEL EVALUATION")

print("=" * 60)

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

print("\nConfusion Matrix:")

print(
    f"True Negative  : {tn}"
)

print(
    f"False Positive : {fp}"
)

print(
    f"False Negative : {fn}"
)

print(
    f"True Positive  : {tp}"
)


# =========================================================
# 15. CREATE DATAFRAME
# =========================================================

metrics_df = pd.DataFrame({

    "Model": [
        "Linear SVM"
    ],

    "Accuracy": [
        accuracy
    ],

    "Precision": [
        precision
    ],

    "Recall": [
        recall
    ],

    "F1 Score": [
        f1
    ],

    "True Negative": [
        tn
    ],

    "False Positive": [
        fp
    ],

    "False Negative": [
        fn
    ],

    "True Positive": [
        tp
    ]

})


# =========================================================
# 16. SAVE RESULTS
# =========================================================

metrics_df.to_csv(
    "models/model_metrics.csv",
    index=False
)


print("\n")
print(
    "Model metrics saved successfully!"
)

print(
    "File: models/model_metrics.csv"
)