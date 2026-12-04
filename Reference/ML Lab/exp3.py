#Decision Tree

from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Dataset
X = [[1, 1], [1, 0], [0, 1], [0, 0],
     [1, 1], [0, 0]]

y = ["Yes", "Yes", "No", "No", "Yes", "No"]

# Create model
model = DecisionTreeClassifier()
model.fit(X, y)

# Prediction
print("Predictions:", model.predict(X))

# Plot tree
plt.figure(figsize=(10, 6))

plot_tree(model,
          feature_names=["Study", "Attendance"],
          class_names=["No", "Yes"],
          filled=True,
          rounded=True,
          fontsize=10)

plt.tight_layout()
plt.show()
