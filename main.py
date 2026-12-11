# Шаг 1. Посчитайте один нейрон
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

x = np.array([3.0, 2.0])
w = np.array([0.5, -1.0])
b = 0.25
z = x @ w + b
print('z:', z, 'ReLU:', max(0, z))

# Шаг 2. Обучите вес на простом правиле
x = np.array([1., 2., 3., 4.])
y = 2*x
weight = 0.0
lr = 0.05
history = []
for epoch in range(30):
    pred = weight*x
    error = pred-y
    loss = np.mean(error**2)
    history.append(loss)
    grad = 2*np.mean(error*x)
    weight -= lr*grad
print('Вес:', round(weight, 4))
print('Loss:', history[0], '->', history[-1])
plt.plot(history, marker='.')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.tight_layout()
plt.savefig('loss.png', dpi=140)
plt.close()

# Шаг 3. Постройте сеть для XOR
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])
net = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh',
                    solver='lbfgs', max_iter=1000, random_state=42)
net.fit(X, y)
print('XOR:', net.predict(X))
print('Слои весов:', [a.shape for a in net.coefs_])
