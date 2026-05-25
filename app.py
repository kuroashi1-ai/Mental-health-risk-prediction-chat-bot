import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Stopwords
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

# Streamlit page settings
st.set_page_config(page_title="Mental Health Detection", page_icon="🧠")

# Title
st.title("🧠 Mental Health Detection System")

st.write(
    "This AI model predicts whether a text shows signs of depression."
)

# Text input
user_input = st.text_area("Enter your thoughts")

# Predict button
if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")

    else:

        cleaned_text = clean_text(user_input)

        # Positive words override
        positive_words = [
    "happy",
    "excited",
    "good",
    "great",
    "love",
    "wonderful",
    "enjoy",
    "joy",
    "smile",
    "hopeful"
]

        if any(word in cleaned_text for word in positive_words):
            prediction = 0
            confidence = 95

        else:
            vectorized_text = vectorizer.transform([cleaned_text])

            prediction = model.predict(vectorized_text)[0]

            probability = model.predict_proba(vectorized_text)[0]

            confidence = round(max(probability) * 100, 2)

        if prediction == 1:
            st.error(f"⚠️ Depression Detected ({confidence}% confidence)")
            st.write("Suggestion: Please talk to someone you trust and take care of your mental health.")

        else:
            st.success(f"✅ No Depression Detected ({confidence}% confidence)")
            st.write("Keep maintaining a healthy and positive lifestyle.")