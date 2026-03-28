# Fake Review Detection using CRNN

## 📌 Project Overview
This project detects whether a product review is Fake or Genuine using a Deep Learning model (CRNN).

## 🚀 Features
- Detects fake vs genuine reviews
- Uses CRNN (CNN + RNN)
- Built with TensorFlow
- Interactive UI using Streamlit

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- NLP (NLTK)
- Streamlit

## 📂 Project Structure
fake-review-detection/
│
├── app.py              # Streamlit UI
├── src/                # Model & training code
├── model.h5            # Trained model
├── tokenizer.pkl       # Tokenizer
├── vectorizer.pkl      # Vectorizer
├── requirements.txt    # Dependencies
└── README.md

## ▶️ How to Run

1. Clone the repo:
git clone https://github.com/lokesh-20345/fake-review-detection.git

2. Install dependencies:
pip install -r requirements.txt

3. Run the app:
streamlit run app.py

## 🧪 Example
Input: "This product is amazing!"
Output: Genuine Review ✅

## 📌 Future Improvements
- Improve model accuracy
- Add dataset visualization
- Deploy online (Streamlit Cloud)

## 👨‍💻 Author
Lokesh
