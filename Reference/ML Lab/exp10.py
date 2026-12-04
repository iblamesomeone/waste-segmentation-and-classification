
import numpy as np
import matplotlib.pyplot as plt

x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1.2,1.9,3.2,3.8,5.1,5.8,7.1,8.2,8.8,10.1])

X = np.c_[np.ones(len(x)), x]

def lwr(q, tau=0.5):
    w = np.exp(-(x-q)**2 / (2*tau**2))
    W = np.diag(w)
    theta = np.linalg.pinv(X.T @ W @ X) @ X.T @ W @ y
    return np.array([1, q]) @ theta

test = np.linspace(1, 10, 100)
pred = [lwr(q) for q in test]

plt.scatter(x, y, color='red', label='Data')
plt.plot(test, pred, label='LWR Curve')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Locally Weighted Regression')
plt.legend()
plt.grid()
plt.show()
