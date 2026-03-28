import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Load data
df = pd.read_csv("../data/reviews.csv")

# Features & labels
X = df['review']
y = df['label']

# Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
with open("../model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save vectorizer
with open("../vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Training completed")