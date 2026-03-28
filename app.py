import streamlit as st
import pickle

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("Fake Review Detection")

review = st.text_area("Enter your review:")

if st.button("Predict"):
    text_vector = vectorizer.transform([review])
    pred = model.predict(text_vector)[0]

    if pred == 0:
        st.error("Fake Review ❌")
    else:
        st.success("Genuine Review ✅")