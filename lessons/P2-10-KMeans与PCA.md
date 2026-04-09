# P2-10：K-Means 聚类与 PCA 降维

> **时长**：90分钟  
> **目标**：掌握聚类和降维两大无监督方法

---

## 一、K-Means 聚类（30分钟）

```python
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np

# 生成数据
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)

# K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

# 可视化
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=30)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
           c='red', marker='X', s=200, label='质心')
plt.title('K-Means 聚类结果')
plt.legend()
plt.show()
```

---

## 二、肘部法则选 K（15分钟）

```python
inertias = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)

plt.plot(K_range, inertias, 'bo-')
plt.axvline(x=4, color='r', linestyle='--', label='最优K=4')
plt.xlabel('K')
plt.ylabel('惯性 (Inertia)')
plt.title('肘部法则')
plt.legend()
plt.show()
```

---

## 三、PCA 降维（25分钟）

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# MNIST 数据降维可视化
from sklearn.datasets import load_digits
digits = load_digits()

pca = PCA(n_components=2)
X_2d = pca.fit_transform(digits.data)

plt.figure(figsize=(10, 8))
for i in range(10):
    mask = digits.target == i
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=str(i), alpha=0.6, s=20)
plt.legend()
plt.title('PCA 降到 2D（手写数字）')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# 保留 95% 方差
pca_full = PCA().fit(digits.data)
cumsum = np.cumsum(pca_full.explained_variance_ratio_)
n_95 = np.argmax(cumsum >= 0.95) + 1
print(f"保留95%方差需要: {n_95} 维（原64维）")
```

---

## 四、检查清单

```
□ K-Means：质心聚类，需指定 K
□ 肘部法则选 K
□ PCA：找方差最大的方向
□ n_components 决定降维后的维度
```

---

## 五、下一课预告

**P3-01：感知机到 MLP**

---

_整理：小爪 🐾_
