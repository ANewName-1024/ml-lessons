# P3-01：感知机到 MLP

> **时长**：60分钟  
> **目标**：理解感知机原理，知道为什么需要多层网络

---

## 一、感知机：最简单的神经元（15分钟）

```python
import numpy as np

class Perceptron:
    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0

    def forward(self, x):
        return 1 if np.dot(x, self.w) + self.b >= 0 else 0

    def train(self, X, y, lr=0.1, epochs=50):
        for _ in range(epochs):
            for x_i, y_i in zip(X, y):
                pred = self.forward(x_i)
                error = y_i - pred
                self.w += lr * error * x_i
                self.b += lr * error

# AND 门
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([0, 0, 0, 1])

p = Perceptron(2)
p.train(X, y)

for x_i, y_i in zip(X, y):
    print(f"{x_i} -> {p.forward(x_i)} (真实: {y_i})")
```

---

## 二、XOR 问题（15分钟）

```
AND: 0,0→0 / 0,1→0 / 1,0→0 / 1,1→1 ✓ 单层可分
XOR: 0,0→0 / 0,1→1 / 1,0→1 / 1,1→0 ✗ 单层不可分！
```

**感知机无法解决 XOR → 需要多层网络**

---

## 三、多层感知机 MLP（15分钟）

```python
# 2层MLP解决XOR
# 输入(2) -> 隐藏(4) -> 输出(1)

class MLP:
    def __init__(self, layer_sizes):
        self.weights = [np.random.randn(a,b)*0.1 
                      for a,b in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.biases = [np.zeros(b) for b in layer_sizes[1:]]

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, x):
        a = x
        for w, b in zip(self.weights, self.biases):
            a = self.sigmoid(a @ w + b)
        return a

mlp = MLP([2, 4, 1])
# XOR 真值表输入
X = np.array([[0,0],[0,1],[1,0],[1,1]])
for x in X:
    print(f"{x} -> {mlp.forward(x)[0]:.3f}")
```

---

## 四、检查清单

```
□ 感知机 = 单层线性分类器
□ XOR 单层无法解决
□ MLP = 多层 = 能解决非线性问题
□ 隐藏层越多，表达能力越强
```

---

## 五、下一课预告

**P3-02：反向传播直观理解**

---

_整理：小爪 🐾_
