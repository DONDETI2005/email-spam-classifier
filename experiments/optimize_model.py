import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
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
# 8. DIFFERENT TF-IDF CONFIGURATIONS
# =========================================================

configs = [

    {
        "name": "Unigrams",
        "ngram_range": (1, 1),
        "min_df": 1
    },

    {
        "name": "Unigrams + Bigrams",
        "ngram_range": (1, 2),
        "min_df": 1
    },

    {
        "name": "Bigrams Only",
        "ngram_range": (2, 2),
        "min_df": 1
    },

    {
        "name": "Unigrams + Bigrams + min_df",
        "ngram_range": (1, 2),
        "min_df": 2
    },

    {
        "name": "Unigrams + Bigrams + min_df 3",
        "ngram_range": (1, 2),
        "min_df": 3
    }

]


# =========================================================
# 9. STORE RESULTS
# =========================================================

results = []


# =========================================================
# 10. TEST EACH CONFIGURATION
# =========================================================

for config in configs:

    print("\n")
    print(
        "Testing:",
        config["name"]
    )


    # -----------------------------------------------------
    # Create TF-IDF
    # -----------------------------------------------------

    tfidf = TfidfVectorizer(

        ngram_range=config["ngram_range"],

        min_df=config["min_df"]

    )


    # -----------------------------------------------------
    # Fit only on training data
    # -----------------------------------------------------

    X_train_tfidf = tfidf.fit_transform(
        X_train
    )


    X_test_tfidf = tfidf.transform(
        X_test
    )


    # -----------------------------------------------------
    # Create Linear SVM
    # -----------------------------------------------------

    model = LinearSVC()


    # -----------------------------------------------------
    # Train
    # -----------------------------------------------------

    model.fit(
        X_train_tfidf,
        y_train
    )


    # -----------------------------------------------------
    # Predict
    # -----------------------------------------------------

    y_pred = model.predict(
        X_test_tfidf
    )


    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # Save result
    # -----------------------------------------------------

    results.append({

        "Configuration":
            config["name"],

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1 Score":
            f1

    })


# =========================================================
# 11. CREATE RESULTS DATAFRAME
# =========================================================

results_df = pd.DataFrame(
    results
)


# =========================================================
# 12. SORT BY F1 SCORE
# =========================================================

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)


# =========================================================
# 13. DISPLAY RESULTS
# =========================================================

print("\n")

print("=" * 80)

print(
    "TF-IDF OPTIMIZATION RESULTS"
)

print("=" * 80)

print(
    results_df.to_string(
        index=False
    )
)


# =========================================================
# 14. BEST CONFIGURATION
# =========================================================

best_result = results_df.iloc[0]


print("\n")

print("=" * 80)

print(
    "BEST TF-IDF CONFIGURATION"
)

print("=" * 80)

print(
    f"Configuration : "
    f"{best_result['Configuration']}"
)

print(
    f"Accuracy      : "
    f"{best_result['Accuracy']:.4f}"
)

print(
    f"Precision     : "
    f"{best_result['Precision']:.4f}"
)

print(
    f"Recall        : "
    f"{best_result['Recall']:.4f}"
)

print(
    f"F1 Score      : "
    f"{best_result['F1 Score']:.4f}"
)


# =========================================================
# 15. SAVE RESULTS
# =========================================================

results_df.to_csv(
    "models/tfidf_optimization.csv",
    index=False
)


print("\n")

print(
    "Optimization results saved successfully!"
)

print(
    "File: models/tfidf_optimization.csv"
) 