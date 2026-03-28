import pickle

# Load model
with open("../model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("../vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def predict_review(text):
    text_vector = vectorizer.transform([text])
    pred = model.predict(text_vector)[0]

    if pred == 0:
        return "Fake Review ❌"
    else:
        return "Genuine Review ✅"

if __name__ == "__main__":
    review = input("Enter review: ")
    print(predict_review(review))