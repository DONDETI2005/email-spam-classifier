import streamlit as st
from predict import predict_message


# Page title
st.title("📧 Email Spam Detection")


# Description
st.write("Enter an email or message below to check whether it is Spam or Ham.")


# Text box
message = st.text_area(
    "Enter your message:",
    height=200
)


# Button
if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        result = predict_message(message)

        if result == "SPAM":
            st.error("🚨 This message is SPAM")

        else:
            st.success("✅ This message is HAM")