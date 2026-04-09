# 第9课：逻辑回归（3小时）

> 课时：3小时  
> 教学目标：掌握分类问题核心算法，理解 sigmoid、交叉熵、AUC 等关键指标

---

## 一、教学内容

### 1.1 分类问题引入（15分钟）

**回归 vs 分类：**

| 问题类型 | 输出 | 例子 |
|----------|------|------|
| **回归** | 连续数值 | 房价预测、股票价格 |
| **分类** | 离散类别 | 垃圾邮件、疾病诊断、图片分类 |

**二分类问题：**
```
输入 → 输出（0 或 1）

邮件 → 垃圾邮件(1) / 正常邮件(0)
肿瘤 → 恶性(1) / 良性(0)
图片 → 猫(1) / 狗(0)
```

**为什么线性回归不行？**
```python
# 肿瘤分类：恶性=1，良性=0
import numpy as np
import matplotlib.pyplot as plt

sizes = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])  # 肿瘤大小(cm)
labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])    # 恶性/良性

# 线性回归
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(sizes.reshape(-1,1), labels)

# 问题：预测值可能超出 [0,1] 范围！
pred = model.predict(sizes.reshape(-1,1))
print(pred)  # 可能出现负数或大于1的值！
```

---

### 1.2 Sigmoid 函数（30分钟）

**核心思想：用 Sigmoid 把任意实数压缩到 (0,1)**

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 测试
z = np.linspace(-10, 10, 100)
y = sigmoid(z)

import matplotlib.pyplot as plt
plt.plot(z, y)
plt.axhline(y=0.5, color='r', linestyle='--', label='决策边界')
plt.axvline(x=0, color='g', linestyle='--')
plt.xlabel('z')
plt.ylabel('σ(z)')
plt.title('Sigmoid 函数')
plt.legend()
plt.grid()
plt.show()

print(f"sigmoid(0) = {sigmoid(0):.4f}")    # 0.5000（分界点）
print(f"sigmoid(2) = {sigmoid(2):.4f}")    # 0.8808
print(f"sigmoid(-3) = {sigmoid(-3):.4f}")  # 0.0474
```

**Sigmoid 的特点：**
```
z → +∞  →  σ(z) → 1
z → -∞  →  σ(z) → 0
z = 0    →  σ(z) = 0.5
```

**在逻辑回归中：**
```
ŷ = σ(wx + b) = 1 / (1 + e^(-(wx+b)))

预测值 ŷ ∈ (0, 1)
可以解释为：属于类别1的概率
```

---

### 1.3 逻辑回归模型（20分钟）

**模型形式：**
```
ŷ = sigmoid(wx + b) = σ(wx + b)

也可以写成：
P(y=1|x) = σ(wx + b)
P(y=0|x) = 1 - σ(wx + b)
```

**决策边界：**
```
ŷ >= 0.5 → 预测为 1
ŷ <  0.5 → 预测为 0

即：wx + b >= 0 → 类别 1
    wx + b <  0 → 类别 0
```

**代码实现：**
```python
class LogisticRegression:
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        # 梯度下降
        for _ in range(self.n_iters):
            z = X @ self.w + self.b
            a = self.sigmoid(z)

            # 计算梯度
            dw = (1/n_samples) * X.T @ (a - y)
            db = (1/n_samples) * np.sum(a - y)

            # 更新
            self.w = self.w - self.lr * dw
            self.b = self.b - self.lr * db

    def predict(self, X):
        z = X @ self.w + self.b
        a = self.sigmoid(z)
        return (a >= 0.5).astype(int)

    def predict_proba(self, X):
        z = X @ self.w + self.b
        a = self.sigmoid(z)
        return a  # 返回属于类别1的概率
```

---

### 1.4 损失函数：交叉熵（45分钟）

**为什么不使用 MSE？**

```python
# MSE 在分类问题中的问题：
# 1. 非凸，有多个局部最优解
# 2. 梯度在两端趋近于0，收敛慢

# 交叉熵（Binary Cross-Entropy）是正确的选择！
def binary_cross_entropy(y_true, y_pred):
    """
    y_true: 真实标签 (0 或 1)
    y_pred: 预测概率 (0 到 1)
    """
    # 防止 log(0)
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
```

**直观理解：**
```
当 y_true = 1 时，损失 = -log(ŷ)
  → ŷ 越接近 1，损失越小
  → ŷ 越接近 0，损失越大（惩罚）

当 y_true = 0 时，损失 = -log(1-ŷ)
  → ŷ 越接近 0，损失越小
  → ŷ 越接近 1，损失越大（惩罚）
```

**数学推导：**
```
损失 = -[y·log(ŷ) + (1-y)·log(1-ŷ)]

对 w 求导得到优雅的梯度：
∂L/∂w = (ŷ - y) · x

这比 MSE 的导数（(ŷ-y)·σ'(z)·x）简洁得多！
```

---

### 1.5 鸢尾花分类实战（30分钟）

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# 加载数据（只用2类，2个特征便于可视化）
iris = load_iris()
X = iris.data
y = iris.target

# 二分类：setosa vs versicolor
mask = y < 2
X, y = X[mask], y[mask]

# 只用前两个特征（便于可视化）
X = X[:, :2]

# 划分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 训练
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# 评估
print(f"准确率: {accuracy_score(y_test, y_pred):.3f}")
print(f"\n混淆矩阵:\n{confusion_matrix(y_test, y_pred)}")
print(f"\n详细报告:\n{classification_report(y_test, y_pred)}")
```

**可视化决策边界：**
```python
import matplotlib.pyplot as plt

def plot_decision_boundary(X, y, model):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                          np.linspace(y_min, y_max, 200))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[y==0, 0], X[y==0, 1], c='blue', label='Class 0')
    plt.scatter(X[y==1, 0], X[y==1, 1], c='red', label='Class 1')
    plt.legend()
    plt.show()

plot_decision_boundary(X, y, model)
```

---

### 1.6 多分类：One-vs-All（20分钟）

**逻辑回归天生是二分类，需要扩展到多分类**

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
X, y = iris.data, iris.target

# 方式1：One-vs-Rest（OvR）
model_ovr = LogisticRegression(multi_class='ovr')
model_ovr.fit(X, y)
print(f"OvR 准确率: {model_ovr.score(X, y):.3f}")

# 方式2：多项式（Softmax）
model_multinomial = LogisticRegression(multi_class='multinomial')
model_multinomial.fit(X, y)
print(f"Softmax 准确率: {model_multinomial.score(X, y):.3f}")
```

**Softmax 函数（多分类 sigmoid）：**
```
P(y=k|x) = e^(z_k) / Σe^(z_j)

对比 sigmoid（二分类）：
P(y=1|x) = e^(z) / (e^(z) + e^(0)) = 1 / (1 + e^(-z))
```

---

### 1.7 评估指标（30分钟）

**准确率（Accuracy）：**
```python
accuracy = (TP + TN) / (TP + TN + FP + FN)
# 整体正确率，但不平衡数据不可靠
```

**精确率（Precision）：**
```python
precision = TP / (TP + FP)
# 预测为正的中，有多少真正是正的
# 场景：垃圾邮件过滤，我们不希望把正常邮件标为垃圾
```

**召回率（Recall）：**
```python
recall = TP / (TP + FN)
# 真正是正的中，有多少被正确预测
# 场景：癌症筛查，我们不希望漏掉真正的癌症患者
```

**F1 Score：**
```python
F1 = 2 * (precision * recall) / (precision + recall)
# Precision 和 Recall 的调和平均
```

**AUC-ROC（最重要！）：**
```python
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# 计算 AUC
y_pred_proba = model.predict_proba(X_test)[:, 1]  # 取正类概率
auc = roc_auc_score(y_test, y_pred_proba)
print(f"AUC: {auc:.3f}")

# 绘制 ROC 曲线
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.plot(fpr, tpr, label=f'AUC={auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.legend()
plt.show()
```

**为什么 AUC 这么好？**
- 不受阈值选择影响
- 综合考虑所有阈值下的表现
- 对不平衡数据鲁棒
- AUC = 0.5 是随机猜测，AUC = 1 是完美分类

---

## 二、关键公式速记卡

```
【模型】
ŷ = σ(wx + b) = 1 / (1 + e^(-(wx+b)))

【损失函数 - BCE】
L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]

【梯度】
∂L/∂w = (ŷ - y) · x
∂L/∂b = ŷ - y

【决策边界】
ŷ >= 0.5 → 类别 1
ŷ <  0.5 → 类别 0

【Softmax（多分类）】
P(y=k) = e^(z_k) / Σe^(z_j)

【评估指标】
Accuracy = (TP+TN) / Total
Precision = TP / (TP+FP)
Recall = TP / (TP+FN)
F1 = 2PR / (P+R)
AUC = ROC曲线下面积
```

---

## 三、课堂练习

### 练习 1：从零实现逻辑回归
```python
import numpy as np
import matplotlib.pyplot as plt

# 生成二分类数据
np.random.seed(42)
class0 = np.random.randn(50, 2) + np.array([-2, -2])
class1 = np.random.randn(50, 2) + np.array([2, 2])
X = np.vstack([class0, class1])
y = np.array([0]*50 + [1]*50)

# 任务：
# 1. 用梯度下降实现逻辑回归
# 2. 绘制决策边界
# 3. 计算训练集准确率

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def fit(X, y, lr=0.1, n_iters=1000):
    # 实现梯度下降
    pass

def predict(X, w, b):
    pass
```

### 练习 2：MNIST 手写数字分类
```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 加载数据
digits = load_digits()
X, y = digits.data, digits.target

# 二分类：数字8 vs 其他
y_binary = (y == 8).astype(int)

# 划分和训练
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.2, random_state=42
)

# 训练（使用多分类，会自动 OvR）
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 评估
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

---

## 四、常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 收敛慢 | 学习率太小 | 增大 lr 或标准化数据 |
| 不收敛 | 学习率太大 | 减小 lr 或用 Adam |
| 准确率低 | 特征不足或非线性边界 | 特征工程或换 SVM/RF |
| AUC=0.5 | 模型完全没有区分能力 | 检查数据标签是否正确 |

---

## 五、延伸阅读

| 内容 | 链接 |
|------|------|
| 吴恩达 ML 第3周 | https://www.coursera.org/learn/machine-learning |
| Scikit-learn LogisticRegression | https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression |

---

## 六、下一课预告

**第10课：决策树与随机森林**

- 信息增益与熵
- ID3 / CART 算法
- 决策树剪枝
- 随机森林集成

---

_整理：小爪 🐾_
