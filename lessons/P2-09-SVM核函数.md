# P2-09：SVM 核函数与实战

> **时长**：60分钟  
> **目标**：理解核函数思想，掌握 SVM 调参

---

## 一、最大间隔分类器（15分钟）

```python
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import numpy as np

# 线性可分数据
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=100, centers=2, random_state=42)

svm = SVC(kernel='linear', C=1e10)
svm.fit(X, y)

# 可视化
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', s=30)
ax = plt.gca()
xlim = ax.get_xlim(); ylim = ax.get_ylim()
xx = np.linspace(xlim[0], xlim[1], 200)
yy = np.linspace(ylim[0], ylim[1], 200)
XX, YY = np.meshgrid(xx, yy)
Z = svm.decision_function(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
ax.contour(XX, YY, Z, levels=[-1, 0, 1], linestyles=['--', '-', '--'])
ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], s=200, facecolors='none', edgecolors='k')
plt.title('SVM 决策边界')
plt.show()
```

---

## 二、核函数思想（15分钟）

**把低维不可分问题映射到高维可分**

```python
# 不同核函数
from sklearn.svm import SVC

svm_linear = SVC(kernel='linear', C=1).fit(X, y)
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale').fit(X, y)  # 最常用
svm_poly = SVC(kernel='poly', degree=3, C=1).fit(X, y)
```

| 核函数 | 适用场景 |
|--------|----------|
| linear | 高维稀疏数据（文本） |
| **rbf** | 默认选择，效果好 |
| poly | 需要多项式边界 |

---

## 三、RBF 核参数（15分钟）

```python
# C：正则化参数
# C 大 → 硬间隔，可能过拟合
# C 小 → 软间隔，更泛化

# gamma：RBF 核参数
# gamma 大 → 每个点影响范围小，边界复杂
# gamma 小 → 影响范围大，边界平滑

from sklearn.model_selection import GridSearchCV

param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.1, 1]}
grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5)
grid.fit(X_train, y_train)
print(f"最佳参数: {grid.best_params_}")
print(f"最佳准确率: {grid.best_score_:.3f}")
```

---

## 四、实战：手写数字识别（15分钟）

```python
from sklearn.svm import SVC
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data, digits.target

svm = SVC(kernel='rbf', C=10, gamma='scale')
svm.fit(X, y)

print(f"准确率: {svm.score(X, y):.3f}")
```

---

## 五、检查清单

```
□ SVM = 最大间隔分类器
□ kernel='rbf' 最常用
□ C 大→硬间隔，C 小→软间隔
□ gamma 控制决策边界复杂度
□ GridSearchCV 找最佳参数
```

---

## 六、下一课预告

**P2-10：K-Means 聚类与 PCA 降维**

---

_整理：小爪 🐾_
