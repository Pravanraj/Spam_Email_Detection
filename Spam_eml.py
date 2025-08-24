import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("spam.csv", encoding="latin-1")
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
    return data

data = load_data()

# Preprocess
X = data['message']
y = data['label'].map({'ham': 0, 'spam': 1})

# Vectorize text
cv = CountVectorizer()
X = cv.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# Streamlit UI
st.title("📧 Spam Email Detection")
st.write(f"Model Accuracy: **{acc*100:.2f}%**")

# User input
user_input = st.text_area("Enter an email or SMS to classify:")

if st.button("Classify"):
    if user_input.strip() != "":
        input_vector = cv.transform([user_input])
        prediction = model.predict(input_vector)[0]
        result = "🚨 Spam" if prediction == 1 else "✅ Not Spam"
        st.subheader(result)
    else:
        st.warning("Please enter a message.")
