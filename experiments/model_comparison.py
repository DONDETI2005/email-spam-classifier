import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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
# 3. REMOVE UNNECESSARY COLUMNS
# =========================================================

df = df.drop(
    columns=["v2"] + extra_cols
)


# =========================================================
# 4. RENAME LABEL COLUMN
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


# =========================================================
# 6. CONVERT LABELS
# =========================================================

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# =========================================================
# 7. FEATURES AND TARGET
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


# =========================================================
# 9. TF-IDF
# =========================================================

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(
    X_train
)

X_test_tfidf = tfidf.transform(
    X_test
)


# =========================================================
# 10. CREATE MODELS
# =========================================================

models = {

    "Naive Bayes":
        MultinomialNB(),

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Linear SVM":
        LinearSVC()
}


# =========================================================
# 11. STORE RESULTS
# =========================================================

results = []


# =========================================================
# 12. TRAIN AND EVALUATE EACH MODEL
# =========================================================

for model_name, model in models.items():

    print(
        f"\nTraining {model_name}..."
    )


    # Train
    model.fit(
        X_train_tfidf,
        y_train
    )


    # Predict
    y_pred = model.predict(
        X_test_tfidf
    )


    # Metrics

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


    # Store results

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1

    })


# =========================================================
# 13. CREATE RESULTS DATAFRAME
# =========================================================

results_df = pd.DataFrame(
    results
)


# =========================================================
# 14. DISPLAY RESULTS
# =========================================================

print("\n")
print("=" * 70)

print(
    "MODEL COMPARISON"
)

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# =========================================================
# 15. FIND BEST MODEL
# =========================================================

best_model = results_df.loc[
    results_df["F1 Score"].idxmax()
]


print("\n")
print("=" * 70)

print(
    "BEST MODEL"
)

print("=" * 70)

print(
    f"Model     : {best_model['Model']}"
)

print(
    f"Accuracy  : {best_model['Accuracy']:.4f}"
)

print(
    f"Precision : {best_model['Precision']:.4f}"
)

print(
    f"Recall    : {best_model['Recall']:.4f}"
)

print(
    f"F1 Score  : {best_model['F1 Score']:.4f}"
)


# =========================================================
# 16. SAVE RESULTS
# =========================================================

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)


print("\n")
print(
    "Model comparison saved successfully!"
)

print(
    "File: models/model_comparison.csv"
)