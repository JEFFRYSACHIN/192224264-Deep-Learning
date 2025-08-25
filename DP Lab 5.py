import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("C:/Users/Jeffry/Downloads/diabetes.csv")

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values.reshape(-1, 1)

scaler = StandardScaler()
X = scaler.fit_transform(X)

lr = 0.01   
n_iter = 1000  
m = len(X)

theta = np.random.randn(X.shape[1] + 1, 1)

X_b = np.c_[np.ones((m, 1)), X]

cost_history = []

for i in range(n_iter):
    gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
    theta = theta - lr * gradients
    cost = np.mean((X_b.dot(theta) - y) ** 2)
    cost_history.append(cost)

print("Final Parameters (Intercept + Coefficients):", theta.ravel())

plt.plot(range(n_iter), cost_history, 'b-')
plt.xlabel("Iterations")
plt.ylabel("Cost (MSE)")
plt.title("Gradient Descent Performance")
plt.show()
