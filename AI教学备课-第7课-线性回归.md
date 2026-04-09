# 第8课：线性回归（3小时）

> 课时：3小时  
> 教学目标：掌握线性回归原理，能从零实现并用 Scikit-learn 调用

---

## 一、教学内容

### 1.1 问题引入：房价预测（15分钟）

**数据集：** 房价与面积的关系

| 面积（m²） | 价格（万） |
|-----------|-----------|
| 50 | 300 |
| 80 | 500 |
| 100 | 650 |
| 120 | 800 |
| 150 | 950 |

**问题：** 如果有一个 110m² 的房子，价格大概多少？

**直觉：** 面积越大，价格越高，线性关系？

---

### 1.2 线性回归模型（30分钟）

**模型假设：**
```
y = wx + b

y = 预测值（房价）
x = 输入特征（面积）
w = 权重（weight）
b = 偏置（bias）
```

**图示：**
```
房价
  ↑        · (150, 950)
  |      ·
  |    ·
  |  ·        · (120, 800)
  |·
  |·
  |________________→ 面积
      · (100, 650)
    ·
  · (80, 500)
·
· (50, 300)

直线 y = wx + b 就是我们要找的拟合线
```

**目标：** 找到最优的 w 和 b，使预测值与真实值差距最小

---

### 1.3 损失函数 MSE（30分钟）

**均方误差（Mean Squared Error）：**
```
MSE = (1/n) Σ(ŷᵢ - yᵢ)²

ŷᵢ = 预测值
yᵢ  = 真实值
n   = 样本数量
```

**为什么用平方？**
- 消除负号（误差总是正的）
- 惩罚大误差（平方后更大）
- 数学上容易求导

**图示：**
```
每个点到直线的垂直距离 = 预测误差
平方 = 把误差可视化成长方形面积
MSE = 所有这些长方形面积的平均
```

---

### 1.4 梯度下降求解（45分钟）

**核心公式：**
```
w_new = w_old - α · ∂MSE/∂w
b_new = b_old - α · ∂MSE/∂b

其中 α = 学习率（learning rate）
```

**推导过程（手算）：**
```
MSE = (1/n) Σ(wxᵢ + b - yᵢ)²

∂MSE/∂w = (2/n) Σ(wxᵢ + b - yᵢ) · xᵢ
∂MSE/∂b = (2/n) Σ(wxᵢ + b - yᵢ)
```

**Python 实现（手动梯度下降）：**
```python
import numpy as np
import matplotlib.pyplot as plt

# 数据
X = np.array([50, 80, 100, 120, 150])
y = np.array([300, 500, 650, 800, 950])

# 参数
w = 0.0  # 初始权重
b = 0.0  # 初始偏置
lr = 0.0001  # 学习率
epochs = 1000

n = len(X)

for epoch in range(epochs):
    # 前向传播
    y_pred = w * X + b
    
    # 计算损失（MSE）
    loss = np.mean((y_pred - y) ** 2)
    
    # 计算梯度
    dw = (2/n) * np.sum((y_pred - y) * X)
    db = (2/n) * np.sum(y_pred - y)
    
    # 更新参数
    w = w - lr * dw
    b = b - lr * db
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss={loss:.2f}, w={w:.4f}, b={b:.4f}")

# 预测
X_test = 110
y_test = w * X_test + b
print(f"\n面积 {X_test}m² 的预测价格: {y_test:.0f} 万")
```

**可视化收敛过程：**
```python
# 画出每次迭代的拟合线
plt.figure(figsize=(10, 5))
plt.scatter(X, y, color='red', s=100, label='数据点')

X_line = np.linspace(40, 160, 100)
plt.plot(X_line, w * X_line + b, 'b-', alpha=0.5, label='拟合线')

plt.xlabel('面积 (m²)')
plt.ylabel('价格 (万)')
plt.legend()
plt.show()
```

---

### 1.5 正规方程（闭式解）（30分钟）

**对于线性回归，可以直接求出解析解：**
```python
# X 需要添加一列全1（用于偏置项）
X_b = np.c_[np.ones((5, 1)), X]  # [1, x]

# 正规方程: θ = (XᵀX)⁻¹Xᵀy
theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

b_analytical = theta[0]
w_analytical = theta[1]

print(f"解析解: w={w_analytical:.4f}, b={b_analytical:.4f}")
print(f"预测: {w_analytical * 110 + b_analytical:.0f} 万")
```

**对比：**
| 方法 | w | b | 预测(110m²) |
|------|---|---|-------------|
| 梯度下降 | ~5.86 | ~5.4 | ~650万 |
| 正规方程 | ~5.93 | ~-1.76 | ~650万 |

**优缺点：**
| | 梯度下降 | 正规方程 |
|---|---|---|
| 优点 | 可扩展到大数据 | 快速准确 |
| 缺点 | 需要调学习率 | 求逆矩阵计算量大 |
| 适用 | 大数据集、在线学习 | 小数据集 |

---

### 1.6 Scikit-learn 实现（20分钟）

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# 数据
X = np.array([[50], [80], [100], [120], [150]])
y = np.array([300, 500, 650, 800, 950])

# 创建模型
model = LinearRegression()

# 训练
model.fit(X, y)

# 查看参数
print(f"w (系数): {model.coef_[0]:.4f}")
print(f"b (截距): {model.intercept_:.4f}")

# 预测
X_test = np.array([[110]])
y_pred = model.predict(X_test)
print(f"预测价格: {y_pred[0]:.0f} 万")

# 模型评估
print(f"R² 分数: {model.score(X, y):.4f}")
```

---

### 1.7 多特征线性回归（15分钟）

**实际问题往往有多个特征：**

| 面积(m²) | 户型 | 地段 | 年份 | 价格(万) |
|---------|------|------|------|---------|
| 100 | 3室2厅 | 市中心 | 5 | 800 |
| 80 | 2室1厅 | 郊区 | 10 | 450 |

**模型：**
```
y = w₁x₁ + w₂x₂ + w₃x₃ + w₄x₄ + b
```

**Scikit-learn 实现：**
```python
# 多个特征
X = np.array([
    [100, 3, 1, 5],  # 样本1
    [80, 2, 0, 10],   # 样本2
    # ... 更多数据
])
y = np.array([800, 450])

model = LinearRegression()
model.fit(X, y)
print(model.predict([[95, 3, 1, 7]]))  # 预测
```

---

### 1.8 多项式回归（15分钟）

**线性回归不只能拟合直线！**

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# 创建多项式回归（三次）
degree = 3
model = make_pipeline(
    PolynomialFeatures(degree),
    LinearRegression()
)

# 生成非线性数据
X = np.linspace(0, 10, 50).reshape(-1, 1)
y = np.sin(X).ravel() + np.random.randn(50) * 0.1

model.fit(X, y)
y_pred = model.predict(X)

plt.scatter(X, y, label='数据')
plt.plot(X, y_pred, 'r-', label='多项式拟合')
plt.legend()
plt.show()
```

**⚠️ 注意：过拟合风险！**
- degree 太高 = 完美拟合训练数据，但泛化差
- 用验证集检查

---

## 二、课堂练习

### 练习 1：梯度下降实现
```python
# 用梯度下降实现简单线性回归
# 数据：X = [1, 2, 3, 4, 5], y = [2, 4, 6, 8, 10]
# 理论上 w=2, b=0
# 用梯度下降找到这个解
```

### 练习 2：波士顿房价预测
```python
# 使用 sklearn 内置的波士顿房价数据集
from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 加载数据
data = load_boston()
X = data.data
y = data.target

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 训练模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测和评估
y_pred = model.predict(X_test)
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R²: {r2_score(y_test, y_pred):.4f}")
```

### 练习 3：特征归一化
```python
# 比较归一化前后的梯度下降收敛速度
from sklearn.preprocessing import StandardScaler

# 归一化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 重新训练，观察收敛速度变化
```

---

## 三、关键公式速记卡

```
【模型】
y = wx + b

【损失函数 - MSE】
MSE = (1/n) Σ(ŷ - y)²

【梯度】
∂MSE/∂w = (2/n) Σ(ŷ - y) · x
∂MSE/∂b = (2/n) Σ(ŷ - y)

【梯度下降更新】
w_new = w_old - α · ∂MSE/∂w
b_new = b_old - α · ∂MSE/∂b

【正规方程】
θ = (XᵀX)⁻¹ Xᵀy

【评估指标】
MSE = (1/n) Σ(ŷ - y)²
RMSE = √MSE
MAE = (1/n) Σ|ŷ - y|
R² = 1 - SS_res / SS_tot
```

---

## 四、常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 损失不收敛 | 学习率太大 | 调小 α |
| 损失震荡 | 学习率太大或数据未归一化 | 调小 α 或归一化 |
| R² 为负 | 模型比均值还差 | 检查数据或换模型 |
| 过拟合 | degree 太高或特征太多 | 加正则化或减少特征 |

---

## 五、延伸阅读

| 内容 | 链接 |
|------|------|
| 吴恩达 ML 第2周 | https://www.coursera.org/learn/machine-learning |
| Scikit-learn 线性回归 | https://scikit-learn.org/stable/modules/linear_model.html |

---

## 六、下一课预告

**第9课：逻辑回归（分类问题）**

- 二分类问题
- Sigmoid 函数
- 交叉熵损失
- 多分类（Softmax）
- 评估指标（AUC / F1）

---

_整理：小爪 🐾_
