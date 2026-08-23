import pandas as pd
import joblib


# =========================================================
# 1. LOAD MODEL
# =========================================================

model = joblib.load(
    "models/spam_classifier.pkl"
)


# =========================================================
# 2. LOAD TF-IDF VECTORIZER
# =========================================================

tfidf = joblib.load(
    "models/tfidf_vectorizer.pkl"
)


# =========================================================
# 3. LOAD TEST RESULTS
# =========================================================

df = pd.read_csv(
    "models/test_results.csv"
)


# =========================================================
# 4. GET MESSAGES
# =========================================================

messages = df["message"]


# =========================================================
# 5. CONVERT TO TF-IDF
# =========================================================

X = tfidf.transform(
    messages
)


# =========================================================
# 6. PREDICT
# =========================================================

predictions = model.predict(
    X
)


# =========================================================
# 7. DECISION SCORE
# =========================================================

decision_scores = model.decision_function(
    X
)


# =========================================================
# 8. ADD PREDICTIONS
# =========================================================

df["prediction"] = predictions

df["decision_score"] = decision_scores


# =========================================================
# 9. FIND INCORRECT PREDICTIONS
# =========================================================

errors = df[
    df["label"] != df["prediction"]
].copy()


# =========================================================
# 10. DISPLAY ERROR COUNT
# =========================================================

print("\n")

print("=" * 70)

print("ERROR ANALYSIS")

print("=" * 70)


print(
    f"\nTotal test messages : {len(df)}"
)

print(
    f"Incorrect messages  : {len(errors)}"
)


# =========================================================
# 11. CHECK IF THERE ARE ERRORS
# =========================================================

if len(errors) == 0:

    print("\n")

    print(
        "No incorrect predictions found! ✅"
    )

    print(
        "The model classified all test messages correctly."
    )

else:

    print("\n")

    print("=" * 70)

    print("INCORRECTLY CLASSIFIED MESSAGES")

    print("=" * 70)


    # =====================================================
    # 12. DISPLAY EACH ERROR
    # =====================================================

    for index, row in errors.iterrows():

        print("\n")

        print(
            f"Message {index + 1}:"
        )

        print(
            row["message"]
        )

        print(
            f"Actual    : {row['actual_result']}"
        )

        print(
            f"Predicted : {row['predicted_result']}"
        )

        print(
            f"Score     : {row['decision_score']:.4f}"
        )

        print("-" * 70)


# =========================================================
# 13. FALSE POSITIVES
# =========================================================

false_positives = df[
    (df["label"] == 0) &
    (df["prediction"] == 1)
]


print("\n")

print("=" * 70)

print("FALSE POSITIVES")

print("=" * 70)


print(
    f"Count: {len(false_positives)}"
)


for index, row in false_positives.iterrows():

    print("\nMessage:")

    print(
        row["message"]
    )

    print(
        f"Score: {row['decision_score']:.4f}"
    )


# =========================================================
# 14. FALSE NEGATIVES
# =========================================================

false_negatives = df[
    (df["label"] == 1) &
    (df["prediction"] == 0)
]


print("\n")

print("=" * 70)

print("FALSE NEGATIVES")

print("=" * 70)


print(
    f"Count: {len(false_negatives)}"
)


for index, row in false_negatives.iterrows():

    print("\nMessage:")

    print(
        row["message"]
    )

    print(
        f"Score: {row['decision_score']:.4f}"
    )


# =========================================================
# 15. SAVE ERROR ANALYSIS
# =========================================================

errors.to_csv(
    "models/error_analysis.csv",
    index=False
)


print("\n")

print(
    "Error analysis saved successfully!"
)

print(
    "File: models/error_analysis.csv"
)