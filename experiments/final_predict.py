import joblib


# =========================================================
# 1. LOAD FINAL MODEL
# =========================================================

model = joblib.load(
    "models/final_spam_classifier.pkl"
)


# =========================================================
# 2. LOAD FINAL TF-IDF
# =========================================================

tfidf = joblib.load(
    "models/final_tfidf_vectorizer.pkl"
)


# =========================================================
# 3. PREDICTION FUNCTION
# =========================================================

def predict_message(message):

    # Convert message to TF-IDF
    message_tfidf = tfidf.transform(
        [message]
    )

    # Predict
    prediction = model.predict(
        message_tfidf
    )[0]

    # Decision score
    score = model.decision_function(
        message_tfidf
    )[0]

    # Convert prediction to text

    if prediction == 1:

        result = "SPAM"

    else:

        result = "HAM"

    return result, score


# =========================================================
# 4. USER INPUT
# =========================================================

print("\n")
print("=" * 60)

print("SPAMBREZE AI - FINAL MODEL TEST")

print("=" * 60)


message = input(
    "\nEnter a message: "
)


# =========================================================
# 5. PREDICT
# =========================================================

result, score = predict_message(
    message
)


# =========================================================
# 6. DISPLAY RESULT
# =========================================================

print("\n")

print("=" * 60)

print("RESULT")

print("=" * 60)


print(
    f"Message    : {message}"
)

print(
    f"Prediction : {result}"
)

print(
    f"Score      : {score:.4f}"
)


# =========================================================
# 7. INTERPRET SCORE
# =========================================================

if score > 0:

    print(
        "\nThe model considers this message "
        "more likely to be SPAM."
    )

else:

    print(
        "\nThe model considers this message "
        "more likely to be HAM."
    )