# 第11课：SVM 支持向量机（2小时）

> 课时：2小时  
> 教学目标：理解最大间隔、支持向量、核函数

---

## 一、最大间隔分类器（40分钟）

**SVM 核心思想：找到一个超平面，使得两侧的"间隔"最大**

```
            间隔（margin）最大
                 ←------→
    ·                           ·
      ·                       ·
        ·      平面       ·
          ·    (w·x+b=0)    ·
        ·                       ·
      ·                           ·
    ·                           ·
                 ←------→
           支持向量（离平面最近的点）
```

```python
from sklearn.svm import SVC
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np

# 生成可分离的数据
X, y = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=1.5)
y = y * 2 - 1  # 转成 -1, +1

# 训练 SVM
svm = SVC(kernel='linear', C=1e10)  # C 很大 = 硬间隔
svm.fit(X, y)

# 绘制
def plot_svm(X, y, svm):
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', s=50, alpha=0.7)
    
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # 创建网格
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 200),
                          np.linspace(ylim[0], ylim[1], 200))
    Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 绘制间隔边界
    ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], 
                linestyles=['--', '-', '--'], alpha=0.8)
    
    # 标记支持向量
    ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
                s=200, facecolors='none', edgecolors='k', linewidths=2)
    
    plt.show()

plot_svm(X, y, svm)
print(f"支持向量数量: {len(svm.support_vectors_)}")
```

---

## 二、软间隔与正则化（30分钟）

**硬间隔问题：数据可能不完全线性可分**

**解决方案：软间隔（Soft Margin）**

```python
# C 控制间隔的"软硬程度"
# C 大 → 硬间隔（严格分类，可能过拟合）
# C 小 → 软间隔（允许一些错误，更泛化）

# 对比不同 C 值
for C in [0.01, 1, 1000]:
    svm = SVC(kernel='linear', C=C)
    svm.fit(X, y)
    print(f"C={C}: 准确率={svm.score(X, y):.3f}, 支持向量数={len(svm.support_vectors_)}")
```

**目标函数：**
```
最小化：||w||² / 2 + C · Σ ξᵢ

subject to: yᵢ(w·xᵢ + b) >= 1 - ξᵢ
            ξᵢ >= 0

ξᵢ = 松弛变量（允许的分类误差）
C  = 正则化参数（间隔宽度 vs 误差容忍度的权衡）
```

---

## 三、核函数（40分钟）

**核心思想：把数据映射到高维空间，使其线性可分**

```
低维不可分 ──映射──→ 高维可分

举例：在一维空间 XOR 问题不可分
x = [0, 0, 1, 1]
y = [0, 1, 0, 1]
→ 无法用一条直线分开

映射到二维：
φ(x) = (x, x²)
(0,0) (0,1) (1,0) (1,1)
→ 可以用一条直线分开！
```

**常用核函数：**

```python
# 线性核（Linear）- 原始空间
svm_linear = SVC(kernel='linear', C=1)
svm_linear.fit(X, y)

# 多项式核（Polynomial）
svm_poly = SVC(kernel='poly', degree=3, C=1)
svm_poly.fit(X, y)

# RBF 核（Radial Basis Function）- 最常用！
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale')
svm_rbf.fit(X, y)
```

**RBF 核公式：**
```
K(x, z) = exp(-γ ||x - z||²)

γ = 1 / (n_features · variance)

γ 大 → 每个点影响范围小 → 决策边界更复杂（可能过拟合）
γ 小 → 每个点影响范围大 → 决策边界更平滑（可能欠拟合）
```

**对比不同核函数：**
```python
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=200, noise=0.2, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, kernel, title in [(axes[0], 'linear', 'Linear'),
                            (axes[1], 'poly', 'Polynomial (deg=3)'),
                            (axes[2], 'rbf', 'RBF')]:
    svm = SVC(kernel=kernel, C=1)
    svm.fit(X, y)
    
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))
    Z = svm.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='bwr')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', s=30, alpha=0.7)
    ax.set_title(f'{title} (acc={svm.score(X, y):.3f})')

plt.tight_layout()
plt.show()
```

---

## 四、SVM 调参技巧（20分钟）

```python
from sklearn.model_selection import GridSearchCV

# 网格搜索最佳参数
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid = GridSearchCV(
    SVC(),
    param_grid,
    cv=5,           # 5折交叉验证
    scoring='accuracy',
    n_jobs=-1        # 使用所有CPU核心
)

grid.fit(X_train, y_train)

print(f"最佳参数: {grid.best_params_}")
print(f"最佳交叉验证准确率: {grid.best_score_:.3f}")

# 用最佳模型预测
best_model = grid.best_estimator_
print(f"测试集准确率: {best_model.score(X_test, y_test):.3f}")
```

**参数选择指南：**

| 场景 | C | gamma | kernel |
|------|---|-------|--------|
| 特征多、样本少 | 小 | 小 | linear |
| 特征少、样本多 | 调参 | 小 | rbf |
| 非线性边界 | 调参 | scale | rbf |

---

## 五、实战：手写数字识别（20分钟）

```python
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
import numpy as np

# 加载数据
digits = load_digits()
X, y = digits.data, digits.target

# 划分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 训练 SVM（先用默认参数）
svm = SVC(kernel='rbf', C=10, gamma='scale')
svm.fit(X_train, y_train)

# 评估
print(f"训练集准确率: {svm.score(X_train, y_train):.3f}")
print(f"测试集准确率: {svm.score(X_test, y_test):.3f}")

# 交叉验证
scores = cross_val_score(svm, X, y, cv=5)
print(f"5折交叉验证: {scores.mean():.3f} ± {scores.std():.3f}")

# 预测几张图片
for i in [0, 100, 200]:
    pred = svm.predict(X[i:i+1])[0]
    print(f"真实: {y[i]}, 预测: {pred}")
```

---

## 六、关键公式速记卡

```
【几何间隔最大化】
min ||w||² / 2
s.t. yᵢ(w·xᵢ + b) >= 1

【软间隔】
min ||w||² / 2 + C · Σ ξᵢ
s.t. yᵢ(w·xᵢ + b) >= 1 - ξᵢ

【RBF 核函数】
K(x, z) = exp(-γ ||x - z||²)

【参数选择】
C 大 → 硬间隔（可能过拟合）
C 小 → 软间隔（更泛化）
γ 大 → 复杂边界（可能过拟合）
γ 小 → 平滑边界
```

---

## 七、SVM vs 其他模型对比

| 模型 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| SVM | 泛化能力强、高维友好 | 对大数据慢、参数敏感 | 中等规模数据、文本分类 |
| 逻辑回归 | 速度快、可解释 | 只能线性 | 大规模数据、需要概率输出 |
| 随机森林 | 鲁棒、不用调参 | 容易过拟合 | 默认首选 |
| 神经网络 | 表达能力最强 | 需要大量数据调参 | 复杂任务 |

---

## 八、下一课预告

**第12课：无监督学习**

- K-Means 聚类
- PCA 降维
- DBSCAN

---

_整理：小爪 🐾_
