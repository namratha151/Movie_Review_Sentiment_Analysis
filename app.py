
import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Load saved files
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("bow.pkl", "rb") as f:
    bow = pickle.load(f)


# Same preprocessing as training
def preprocess_text(review):

    review = review.lower()

    review = re.sub(r'[^a-zA-Z\s]', '', review)

    words = review.split()

    words = [word for word in words if word not in stop_words]

    words = [stemmer.stem(word) for word in words]

    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)


# Streamlit UI
st.set_page_config(
    page_title="Movie Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review and let Machine Learning "
    "predict whether the review is positive or negative."
)

review = st.text_area(
    "Enter your movie review:",
    height=150,
    placeholder="Example: The movie was fantastic..."
)

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")

    else:
        # Preprocessing
        clean_review = preprocess_text(review)

        # Feature engineering
        review_vector = bow.transform([clean_review])

        # Prediction
        prediction = model.predict(review_vector)

        if prediction[0] == 1:
            st.success("😊 POSITIVE REVIEW")
        else:
            st.error("😞 NEGATIVE REVIEW")

        with st.expander("View preprocessing details"):
            st.write("Original Review:", review)
            st.write("Cleaned Review:", clean_review)
            st.write("BOW Shape:", review_vector.shape)
