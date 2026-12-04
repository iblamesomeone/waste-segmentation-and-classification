# SVC

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Dataset
X = [[1, 2], [2, 3], [3, 3], [6, 5], [7, 8], [8, 7]]
y = [0, 0, 0, 1, 1, 1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create SVM model
model = SVC(kernel='linear')

# Train the model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Predicted:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))