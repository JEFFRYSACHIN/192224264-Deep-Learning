import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("C:/Users/Jeffry/Downloads/diabetes.csv")

X = data.iloc[:, :-1]  
y = data.iloc[:, -1]   

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

overfit_tree = DecisionTreeClassifier(max_depth=None, random_state=42)
overfit_tree.fit(X_train, y_train)

train_acc = accuracy_score(y_train, overfit_tree.predict(X_train))
test_acc = accuracy_score(y_test, overfit_tree.predict(X_test))

print("Training Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)
print("Overfitting Gap:", train_acc - test_acc)
