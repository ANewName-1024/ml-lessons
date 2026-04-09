# P0-06：特征值、PCA 与 SVD 详解

> **时长**：90分钟  
> **目标**：深入理解特征值几何意义、SVD 分解、PCA 详细步骤

---

## 一、特征值与特征向量（20分钟）

**定义：**
```
Ax = λx

A：矩阵 (n×n)
x：特征向量（方向不变）
λ：特征值（缩放倍数）
```

**几何直观：**
- 沿特征向量方向，矩阵 A 的作用只是简单的缩放
- λ > 1：拉伸；0 < λ < 1：压缩；λ < 0：反向

```python
import numpy as np

A = np.array([[4, 2],
              [1, 3]])

eigenvalues, eigenvectors = np.linalg.eig(A)

print(f"特征值: {eigenvalues}")  # [5, 2]
print(f"特征向量:\n{eigenvectors}")

# 验证：Ax = λx
for i in range(len(eigenvalues)):
    lhs = A @ eigenvectors[:, i]
    rhs = eigenvalues[i] * eigenvectors[:, i]
    print(f"Ax_{i+1} = {lhs.round(5)}")
    print(f"λ_{i+1}x_{i+1} = {rhs.round(5)}")
    print(f"相等: {np.allclose(lhs, rhs)}")
```

---

## 二、特征值分解几何意义（15分钟）

```
A = V Λ V⁻¹

其中：
- V：特征向量组成的矩阵（列是特征向量）
- Λ：对角矩阵，对角线是特征值
- V⁻¹：特征向量矩阵的逆

几何解释：
- V⁻¹：将向量转换到特征向量坐标系
- Λ：沿各坐标轴缩放
- V：转换回原始坐标系

本质：任何对称矩阵 A 都可以分解为"旋转-缩放-逆旋转"
```

```python
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2, 1],
              [1, 2]])

eigenvalues, eigenvectors = np.linalg.eig(A)

print(f"特征值: {eigenvalues}")
print(f"特征向量:\n{eigenvectors}")

# 验证分解
Lambda = np.diag(eigenvalues)
V = eigenvectors
reconstructed = V @ Lambda @ np.linalg.inv(V)
print(f"重构矩阵 A:\n{reconstructed.round(5)}")
print(f"原始矩阵 A:\n{A}")
print(f"相等: {np.allclose(reconstructed, A)}")
```

---

## 三、SVD 奇异值分解（25分钟）

```
SVD 分解： A = U Σ Vᵀ

其中：
- U：(m×m) 正交矩阵，左奇异向量
- Σ：(m×n) 对角矩阵，奇异值
- Vᵀ：(n×n) 正交矩阵，右奇异向量

与特征值分解的区别：
- 特征值分解：A = V Λ V⁻¹，要求 A 是方阵
- SVD：A = U Σ Vᵀ，对任意 m×n 矩阵都成立

几何意义：
- Vᵀ：旋转到"行空间"坐标系
- Σ：沿坐标轴缩放（奇异值）
- U：旋转到"列空间"坐标系
```

```python
import numpy as np

A = np.array([[1, 2],
              [3, 4],
              [5, 6]])

# SVD 分解
U, singular_values, Vt = np.linalg.svd(A)

print(f"U (左奇异向量):\n{U.round(4)}")
print(f"奇异值: {singular_values.round(4)}")
print(f"Vᵀ (右奇异向量):\n{Vt.round(4)}")

# 重构
Sigma = np.zeros_like(A)
Sigma[:min(A.shape), :min(A.shape)] = np.diag(singular_values)
reconstructed = U @ Sigma @ Vt
print(f"重构 A:\n{reconstructed.round(2)}")
print(f"原始 A:\n{A}")
```

**SVD 与特征值的关系：**
```python
# AAᵀ 和 AᵀA 的特征值是奇异值的平方
AAT = A @ A.T
ATA = A.T @ A

eigenvalues_AAT, _ = np.linalg.eig(AAT)
eigenvalues_ATA, _ = np.linalg.eig(ATA)

print(f"AAᵀ 特征值: {np.sort(eigenvalues_AAT.real)[::-1]}")
print(f"AᵀA 特征值: {np.sort(eigenvalues_ATA.real)[::-1]}")
print(f"奇异值²: {singular_values**2}")
```

---

## 四、可视化特征向量与 SVD（15分钟）

```python
import matplotlib.pyplot as plt
import numpy as np

A = np.array([[2, 1],
              [1, 2]])

eigenvalues, eigenvectors = np.linalg.eig(A)
U, singular_values, Vt = np.linalg.svd(A)

# 原始单位圆上的点
theta = np.linspace(0, 2*np.pi, 200)
unit_circle = np.array([np.cos(theta), np.sin(theta)])

# 变换后的点
transformed = A @ unit_circle

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(unit_circle[0], unit_circle[1], 'b-', alpha=0.5, label='单位圆')
plt.plot(transformed[0], transformed[1], 'r-', linewidth=2, label='A·单位圆')

origin = [0, 0]
for i in range(len(eigenvalues)):
    vec = eigenvectors[:, i]
    scale = eigenvalues[i]
    plt.arrow(origin[0], origin[1], vec[0]*scale*0.8, vec[1]*scale*0.8,
              head_width=0.15, head_length=0.1, fc='green', ec='green')
    plt.text(vec[0]*scale*0.9, vec[1]*scale*0.9, f'λ={scale:.1f}', color='green')

plt.axhline(0, color='k', linewidth=0.5)
plt.axvline(0, color='k', linewidth=0.5)
plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.title('特征向量：沿此方向只有缩放，没有旋转')
plt.legend()

plt.subplot(1, 2, 2)
# SVD 可视化
sigma1, sigma2 = singular_values
v1, v2 = Vt.T[:, 0], Vt.T[:, 1]

plt.plot(unit_circle[0], unit_circle[1], 'b-', alpha=0.3, label='单位圆')
# SVD 变换后的椭圆
ellipse = np.array([v1 * sigma1 * np.cos(theta) + v2 * sigma2 * np.sin(theta),
                     v1 * sigma1 * (-np.sin(theta)) + v2 * sigma2 * np.cos(theta)])
plt.plot(ellipse[0], ellipse[1], 'r-', linewidth=2, label='SVD 变换')

plt.axhline(0, color='k', linewidth=0.5)
plt.axvline(0, color='k', linewidth=0.5)
plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.title(f'SVD：奇异值 σ₁={sigma1:.2f}, σ₂={sigma2:.2f}')
plt.legend()

plt.tight_layout()
plt.show()
```

---

## 五、PCA 详细步骤（25分钟）

```
PCA 完整步骤：

1. 中心化：X' = X - mean(X)
2. 计算协方差矩阵：C = (X'ᵀ X') / (n-1)
3. 特征值分解：C = V Λ Vᵀ
4. 选择主成分：按特征值降序排列，取前 k 个
5. 投影：Y = X' V_k
6. 可选：重构 X_reconstructed = Y V_kᵀ + mean(X)
```

```python
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 生成有相关性的数据
np.random.seed(42)
x = np.random.randn(200)
y = 0.8 * x + 0.5 * np.random.randn(200)
X = np.stack([x, y], axis=1)

# ========== Step 1: 中心化 ==========
X_centered = X - X.mean(axis=0)
print(f"原始均值: {X.mean(axis=0)}")
print(f"中心化后均值: {X_centered.mean(axis=0).round(10)}")

# ========== Step 2: 计算协方差矩阵 ==========
cov = np.cov(X_centered.T)
print(f"协方差矩阵:\n{cov.round(4)}")
# 协方差矩阵解释：
# cov[0,0] = x 的方差
# cov[1,1] = y 的方差
# cov[0,1] = cov[1,0] = x 和 y 的协方差

# ========== Step 3: 特征值分解 ==========
eigenvalues, eigenvectors = np.linalg.eig(cov)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

print(f"特征值（从大到小）: {eigenvalues.round(4)}")
print(f"主成分方向（第一主成分 PC1）: {eigenvectors[:, 0].round(4)}")
print(f"次主成分方向（PC2）: {eigenvectors[:, 1].round(4)}")

# ========== Step 4: 选择主成分 ==========
# 通常选择特征值 > 1 的主成分，或累计方差贡献 > 95%
total_var = np.sum(eigenvalues)
var_explained = eigenvalues / total_var
cumsum = np.cumsum(var_explained)

print(f"\n方差解释比例:")
for i, (ve, cs) in enumerate(zip(var_explained, cumsum)):
    print(f"PC{i+1}: {ve:.2%} (累计: {cs:.2%})")

# 选择 k=1 个主成分
k = 1
selected_eigenvectors = eigenvectors[:, :k]

# ========== Step 5: 投影 ==========
X_reduced = X_centered @ selected_eigenvectors
print(f"\n降维后形状: {X_reduced.shape}")  # (200, 1)

# ========== Step 6: 重构（用于计算重建误差） ==========
X_reconstructed = X_reduced @ selected_eigenvectors.T + X.mean(axis=0)
reconstruction_error = np.mean((X - X_reconstructed) ** 2)
print(f"重建误差（MSE）: {reconstruction_error:.6f}")
```

---

## 六、PCA 降维实战（10分钟）

```python
from sklearn.decomposition import PCA
import numpy as np

# 2D → 1D 降维
pca = PCA(n_components=1)
X_reduced = pca.fit_transform(X)

print(f"原始形状: {X.shape}")     # (200, 2)
print(f"降维后形状: {X_reduced.shape}")  # (200, 1)

# 重构回去
X_reconstructed = pca.inverse_transform(X_reduced)
reconstruction_error = np.mean((X - X_reconstructed) ** 2)
print(f"重建误差（MSE）: {reconstruction_error:.4f}")

# 验证：只用1个主成分保留了大部分方差
print(f"保留方差比例: {pca.explained_variance_ratio_.sum():.2%}")
```

---

## 七、SVD 在 PCA 中的应用（10分钟）

```python
# SVD 实现 PCA（数值更稳定）
U, s, Vt = np.linalg.svd(X_centered)

# 奇异值与特征值的关系
print(f"奇异值: {s}")
print(f"特征值: {np.sqrt(eigenvalues) * np.sqrt(len(X) - 1)}")

# PCA 的 SVD 方式
k = 1
PC = Vt.T[:, :k]
X_pca_svd = X_centered @ PC

# 验证与 sklearn PCA 结果一致
print(f"\nSVD PCA 降维结果前5个:\n{X_pca_svd[:5].flatten()}")
print(f"sklearn PCA 降维结果前5个:\n{X_reduced[:5].flatten()}")
```

---

## 八、检查清单

```
□ 特征值/特征向量：Ax = λx，几何上只有缩放没有旋转
□ 特征值分解：A = VΛV⁻¹，只适用于方阵
□ SVD：A = UΣVᵀ，适用任意矩阵
□ 奇异值 σ 与特征值 λ 的关系：σ = √λ（对 AAᵀ 或 AᵀA）
□ PCA = 中心化 + 协方差矩阵 + 特征值分解
□ 选择主成分：特征值大 → 方差大 → 重要
□ 降维后重构误差 = 丢弃的方差之和
```

---

## 九、课后练习

```python
import numpy as np

# 练习1：手动实现 PCA
X = np.array([[2, 3], [3, 4], [5, 6], [7, 8]])

# 1. 中心化
X_centered = X - X.mean(axis=0)

# 2. 计算协方差矩阵
cov = X_centered.T @ X_centered / (len(X) - 1)

# 3. 求特征值和特征向量
eigenvalues, eigenvectors = np.linalg.eig(cov)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# 4. 第一主成分
pc1 = eigenvectors[:, 0]
print(f"第一主成分: {pc1.round(3)}")
print(f"解释方差: {eigenvalues[0]/eigenvalues.sum():.2%}")

# 练习2：SVD 实现 PCA
U, s, Vt = np.linalg.svd(X_centered)
print(f"SVD 主成分: {Vt.T[:, 0].round(3)}")
```

---

## 十、下一课预告

**P0-07：概率基础与贝叶斯定理**

---

_整理：小爪 🐾_
