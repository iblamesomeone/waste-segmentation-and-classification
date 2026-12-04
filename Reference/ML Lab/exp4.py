# ID3 Algorithm

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Dataset
data = {
    'Outlook':['Sunny','Sunny','Overcast','Rain','Rain','Rain',
               'Overcast','Sunny','Sunny','Rain','Sunny',
               'Overcast','Overcast','Rain'],

    'Temperature':['Hot','Hot','Hot','Mild','Cool','Cool',
                   'Cool','Mild','Cool','Mild','Mild',
                   'Mild','Hot','Mild'],

    'Humidity':['High','High','High','High','Normal','Normal',
                'Normal','High','Normal','Normal','Normal',
                'High','Normal','High'],

    'Wind':['Weak','Strong','Weak','Weak','Weak','Strong',
            'Strong','Weak','Weak','Weak','Strong',
            'Strong','Weak','Strong'],

    'PlayTennis':['No','No','Yes','Yes','Yes','No',
                  'Yes','No','Yes','Yes','Yes',
                  'Yes','Yes','No']
}

df = pd.DataFrame(data)

# Encode categorical values
le = LabelEncoder()

for column in df.columns:
    df[column] = le.fit_transform(df[column])

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Build ID3 Decision Tree
clf = DecisionTreeClassifier(criterion='entropy')
clf.fit(X, y)

# Predict training data
predictions = clf.predict(X)

print("Predictions:")
print(predictions)

print("\nTraining Accuracy:")
print(clf.score(X, y))