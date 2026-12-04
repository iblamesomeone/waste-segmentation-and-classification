#Linear and Logistic Regression

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

# Dataset
data = pd.DataFrame({
    'Hours': [1, 2, 3, 4, 5],
    'Marks': [35, 40, 50, 60, 70],
    'Pass': [0, 0, 1, 1, 1]
})

# Linear Regression
x = data[['Hours']]
y = data['Marks']

linear = LinearRegression()
linear.fit(x, y)

print("Linear Regression Prediction:", linear.predict([[6]])[0])

# Logistic Regression
y = data['Pass']

logistic = LogisticRegression()
logistic.fit(x, y)

print("Logistic Regression Prediction:", logistic.predict([[6]])[0])
