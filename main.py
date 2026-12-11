# Шаг 1. Посчитайте один нейрон
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

x = np.array([3.0, 2.0])
w = np.array([0.5, -1.0])
b = 1.0
z = x @ w + b
print('z:', z, 'ReLU:', max(0, z))

# Шаг 2. Обучите вес на простом правиле
x = np.array([1., 2., 3., 4.])
y = 2*x
for lr in [0.01, 0.05, 0.15]:
    weight = 0.0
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
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

for hidden in [(2,), (8,)]:
    net = MLPClassifier(hidden_layer_sizes=hidden, activation='tanh',
                        solver='lbfgs', random_state=42)
    net.fit(X, y)
    print(hidden, 'прогноз:', net.predict(X), 'слои:', [a.shape for a in net.coefs_])

net = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh',
                    solver='lbfgs', alpha=0.1, random_state=42)
net.fit(X, y)
print('alpha=0.1 прогноз:', net.predict(X), 'слои:', [a.shape for a in net.coefs_])

#Дробные входы между 0 и 1.
tests = np.array([[0.5, 0.5], [0.3, 0.7], [0.9, 0.9]])
for t in tests:
    print(t, '->', net.predict([t])[0], 'P(класс 1) =', net.predict_proba([t])[0][1])
