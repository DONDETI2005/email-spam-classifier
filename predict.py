import joblib
import numpy as np


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load(
    "models/spam_classifier.pkl"
)


# =========================================================
# LOAD TF-IDF
# =========================================================

tfidf = joblib.load(
    "models/tfidf_vectorizer.pkl"
)


# =========================================================
# PREDICT MESSAGE
# =========================================================

def predict_message(message):

    # Convert message to TF-IDF
    message_tfidf = tfidf.transform(
        [message]
    )

    # Prediction
    prediction = model.predict(
        message_tfidf
    )[0]

    # SVM decision score
    decision_score = model.decision_function(
        message_tfidf
    )[0]

    # Confidence estimate
    confidence = (
        1 /
        (
            1 +
            np.exp(
                -abs(decision_score)
            )
        )
    ) * 100

    # =====================================================
    # GET IMPORTANT WORDS
    # =====================================================

    feature_names = np.array(
        tfidf.get_feature_names_out()
    )

    # Convert sparse vector to array
    values = message_tfidf.toarray()[0]

    # SVM coefficients
    coefficients = model.coef_[0]

    # Contribution of each word
    contributions = values * coefficients

    # Get non-zero features
    non_zero_indices = np.where(
        values > 0
    )[0]

    word_contributions = []

    for index in non_zero_indices:

        word = feature_names[index]

        contribution = contributions[index]

        word_contributions.append(
            (
                word,
                contribution
            )
        )

    # Sort by absolute contribution
    word_contributions.sort(
        key=lambda x: abs(x[1]),
        reverse=True
    )

    # Top 8 important words
    important_words = (
        word_contributions[:8]
    )

    # =====================================================
    # RESULT
    # =====================================================

    if prediction == 1:

        result = "SPAM"

    else:

        result = "HAM"

    return (
        result,
        confidence,
        important_words
    )