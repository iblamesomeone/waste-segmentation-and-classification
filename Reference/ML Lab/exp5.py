# Naïve Bayes

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample text documents
documents = [
     "The product quality is excellent",
    "I am very happy with the service",
    "This laptop performs amazingly well",
    "The experience was wonderful",
    "I highly recommend this product",

    "The product is very poor",
    "I am disappointed with the service",
    "This laptop is extremely slow",
    "The experience was terrible",
    "I do not recommend this product"
]

# Class labels
labels = [
     "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",

    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative"
]
]

# Convert text into vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42
)

# Train Naive Bayes model
classifier = MultinomialNB()
classifier.fit(X_train, y_train)

# Prediction
y_pred = classifier.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Predicted Labels:", y_pred)
print("Actual Labels:", y_test)
print("Accuracy:", accuracy)

# Test with new document
new_doc = ["python and machine learning"]
new_vector = vectorizer.transform(new_doc)

prediction = classifier.predict(new_vector)

print("\nNew Document:", new_doc[0])
print("Predicted Category:", prediction[0])