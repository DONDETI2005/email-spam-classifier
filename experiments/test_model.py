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
# 3. TEST MESSAGES
# =========================================================

test_messages = [

    # ---------------- HAM ----------------

    "Hey, are you coming to college tomorrow?",

    "Can you send me the project report?",

    "Your meeting is scheduled for 10 AM tomorrow.",

    "Mom asked me to call her when I reach home.",

    "Let's meet at the library after lunch.",


    # ---------------- SPAM ----------------

    "Congratulations! You have won a free prize. Click here to claim now!",

    "URGENT! You have won 10 lakh rupees. Call now to claim your reward.",

    "You are selected as a lucky winner. Claim your cash prize immediately.",

    "FREE entry to win a brand new car. Text WIN to 12345.",

    "Get a special discount today only. Click the link to claim your offer."

]


# =========================================================
# 4. CONVERT MESSAGES TO TF-IDF
# =========================================================

messages_tfidf = tfidf.transform(
    test_messages
)


# =========================================================
# 5. MAKE PREDICTIONS
# =========================================================

predictions = model.predict(
    messages_tfidf
)


# =========================================================
# 6. DISPLAY RESULTS
# =========================================================

print("\n")

print("=" * 80)

print("SPAMBREZE AI - MODEL TESTING")

print("=" * 80)


for message, prediction in zip(
    test_messages,
    predictions
):

    if prediction == 1:

        result = "SPAM"

    else:

        result = "HAM"


    print("\nMessage:")
    print(message)

    print(
        f"Prediction: {result}"
    )

    print("-" * 80)