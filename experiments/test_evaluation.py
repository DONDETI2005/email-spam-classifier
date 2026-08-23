import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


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
# 3. CREATE TEST DATA
# =========================================================
#
# label:
# 0 = HAM
# 1 = SPAM
#

test_data = [

    # ---------------- HAM ----------------

    {
        "message": "Hey, are you coming to college tomorrow?",
        "label": 0
    },

    {
        "message": "Can you send me the project report?",
        "label": 0
    },

    {
        "message": "Your meeting is scheduled for 10 AM tomorrow.",
        "label": 0
    },

    {
        "message": "Mom asked me to call her when I reach home.",
        "label": 0
    },

    {
        "message": "Let's meet at the library after lunch.",
        "label": 0
    },

    {
        "message": "Please call me when you are free.",
        "label": 0
    },

    {
        "message": "Your Amazon order has been delivered.",
        "label": 0
    },

    {
        "message": "Can you please send me the assignment?",
        "label": 0
    },


    # ---------------- SPAM ----------------

    {
        "message":
        "Congratulations! You have won a free prize. Click here to claim now!",
        "label": 1
    },

    {
        "message":
        "URGENT! You have won 10 lakh rupees. Call now to claim your reward.",
        "label": 1
    },

    {
        "message":
        "You are selected as a lucky winner. Claim your cash prize immediately.",
        "label": 1
    },

    {
        "message":
        "FREE entry to win a brand new car. Text WIN to 12345.",
        "label": 1
    },

    {
        "message":
        "Get a special discount today only. Click the link to claim your offer.",
        "label": 1
    },

    {
        "message":
        "You have won a FREE iPhone. Claim your reward now!",
        "label": 1
    },

    {
        "message":
        "URGENT! Claim your FREE reward immediately!",
        "label": 1
    },

    {
        "message":
        "Congratulations! You have been selected for a cash reward.",
        "label": 1
    }

]


# =========================================================
# 4. CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(
    test_data
)


# =========================================================
# 5. CONVERT MESSAGES INTO TF-IDF
# =========================================================

X_test = tfidf.transform(
    df["message"]
)


# =========================================================
# 6. ACTUAL LABELS
# =========================================================

y_actual = df["label"]


# =========================================================
# 7. PREDICT
# =========================================================

y_predicted = model.predict(
    X_test
)


# =========================================================
# 8. ADD PREDICTIONS TO DATAFRAME
# =========================================================

df["prediction"] = y_predicted


# =========================================================
# 9. CONVERT PREDICTIONS TO TEXT
# =========================================================

df["actual_result"] = df["label"].map({
    0: "HAM",
    1: "SPAM"
})


df["predicted_result"] = df["prediction"].map({
    0: "HAM",
    1: "SPAM"
})


# =========================================================
# 10. CHECK CORRECT / INCORRECT
# =========================================================

df["correct"] = (
    df["label"] ==
    df["prediction"]
)


# =========================================================
# 11. EVALUATION METRICS
# =========================================================

accuracy = accuracy_score(
    y_actual,
    y_predicted
)


precision = precision_score(
    y_actual,
    y_predicted,
    zero_division=0
)


recall = recall_score(
    y_actual,
    y_predicted,
    zero_division=0
)


f1 = f1_score(
    y_actual,
    y_predicted,
    zero_division=0
)


# =========================================================
# 12. CONFUSION MATRIX
# =========================================================

tn, fp, fn, tp = confusion_matrix(
    y_actual,
    y_predicted
).ravel()


# =========================================================
# 13. DISPLAY RESULTS
# =========================================================

print("\n")

print("=" * 70)

print("REAL-WORLD TEST EVALUATION")

print("=" * 70)


for index, row in df.iterrows():

    print("\nMessage:")
    print(row["message"])

    print(
        f"Actual     : {row['actual_result']}"
    )

    print(
        f"Predicted  : {row['predicted_result']}"
    )

    if row["correct"]:

        print(
            "Result     : CORRECT ✅"
        )

    else:

        print(
            "Result     : INCORRECT ❌"
        )

    print("-" * 70)


# =========================================================
# 14. PRINT OVERALL PERFORMANCE
# =========================================================

print("\n")

print("=" * 70)

print("TEST PERFORMANCE")

print("=" * 70)

print(
    f"Accuracy  : {accuracy:.2%}"
)

print(
    f"Precision : {precision:.2%}"
)

print(
    f"Recall    : {recall:.2%}"
)

print(
    f"F1 Score  : {f1:.2%}"
)


# =========================================================
# 15. CONFUSION MATRIX
# =========================================================

print("\n")

print("CONFUSION MATRIX")

print("-" * 40)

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
# 16. COUNT CORRECT / INCORRECT
# =========================================================

correct_count = df["correct"].sum()

incorrect_count = (
    len(df) -
    correct_count
)


print("\n")

print("TEST SUMMARY")

print("-" * 40)

print(
    f"Total messages     : {len(df)}"
)

print(
    f"Correct predictions: {correct_count}"
)

print(
    f"Incorrect           : {incorrect_count}"
)


# =========================================================
# 17. SAVE TEST RESULTS
# =========================================================

df.to_csv(
    "models/test_results.csv",
    index=False
)


print("\n")

print(
    "Test results saved successfully!"
)

print(
    "File: models/test_results.csv"
)