# 第2课：线性代数基础（3.5小时）

> 课时：3.5小时  
> 教学目标：掌握向量、矩阵、空间变换，理解神经网络的空间本质

---

## 一、教学内容

### 1.1 向量：数据的表示（30分钟）

**向量的定义：**
```
向量 = 有大小和方向的量
在计算机中 = 一维数组
```

**生活类比：** RGB 颜色值 (255, 128, 0) 就是一个三维向量

**Python 表示：**
```python
import numpy as np

# 列向量（3行1列）
v = np.array([[3], [4], [1]])
print(v.shape)  # (3, 1)

# 行向量
v_row = np.array([3, 4, 1])
print(v_row.shape)  # (3,)
```

**向量运算：**
```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)    # 加法：[5, 7, 9]
print(a - b)    # 减法：[-3, -3, -3]
print(2 * a)    # 数乘：[2, 4, 6]
print(a * b)    # 逐元素乘法：[4, 10, 18]  ★不是矩阵乘法★
```

**点积（Dot Product）— 最重要的运算：**
```python
# 两种写法
dot = np.dot(a, b)       # 1*4 + 2*5 + 3*6 = 32
dot = a @ b              # Python 3.5+ 写法

# 几何意义：a · b = |a||b|cos(θ)
# cos(θ) = (a · b) / (|a||b|)
# 点积为正 → 方向相近
# 点积为负 → 方向相反
# 点积为0 → 正交（垂直）
```

**向量的模（长度）：**
```python
norm = np.linalg.norm(a)  # √(1²+2²+3²) = √14
```

---

### 1.2 矩阵：数据的组织（40分钟）

**矩阵 = 二维数组**

**Python 表示：**
```python
# 2x3 矩阵（2行3列）
A = np.array([[1, 2, 3],
              [4, 5, 6]])
print(A.shape)  # (2, 3)
```

**常用矩阵：**

| 类型 | 定义 | Python |
|------|------|--------|
| 方阵 | 行数=列数 | `np.eye(3)` → 3x3单位阵 |
| 零矩阵 | 全部0 | `np.zeros((2,3))` |
| 1矩阵 | 全部1 | `np.ones((2,3))` |
| 对角矩阵 | 对角线外为0 | `np.diag([1,2,3])` |
| 转置 | 行变列 | `A.T` |
| 逆矩阵 | AA⁻¹=I | `np.linalg.inv(A)` |

**矩阵加法与数乘：**
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(A + B)       # 逐元素相加
print(2 * A)      # 数乘
```

**矩阵乘法（MatMul）— 神经网络核心：**
```python
# 矩阵乘法规则：(m×n) @ (n×p) = (m×p)
A = np.array([[1, 2], [3, 4]])      # 2x2
B = np.array([[5, 6], [7, 8]])      # 2x2
C = A @ B                            # 2x2

# 手算验证：
# C[0,0] = 1*5 + 2*7 = 19
# C[0,1] = 1*6 + 2*8 = 22
# C[1,0] = 3*5 + 4*7 = 43
# C[1,1] = 3*6 + 4*8 = 50
```

**⚠️ 特别注意：**
- `A * B` 是逐元素乘法（element-wise）
- `A @ B` 是矩阵乘法（matmul）
- 维度不匹配会报错！

---

### 1.3 矩阵的几何意义：空间变换（45分钟）

**这是理解神经网络的关键！**

**旋转变换：**
```python
import matplotlib.pyplot as plt
import numpy as np

# 旋转矩阵（逆时针旋转 θ）
theta = np.radians(45)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])

# 一个正方形顶点
square = np.array([[0,0], [1,0], [1,1], [0,1], [0,0]]).T
rotated = R @ square

plt.figure(figsize=(6,6))
plt.plot(square[0], square[1], 'b-o', label='Original')
plt.plot(rotated[0], rotated[1], 'r-o', label='Rotated 45°')
plt.legend()
plt.axis('equal')
plt.grid()
plt.show()
```

**缩放变换：**
```python
S = np.array([[2, 0],
              [0, 0.5]])  # x放大2倍，y缩小到0.5倍
```

**剪切变换：**
```python
H = np.array([[1, 1],
              [0, 1]])  # 水平剪切
```

**组合变换：** 多个矩阵相乘 = 组合变换
```python
# 先旋转，再缩放
transformed = S @ R @ original
```

---

### 1.4 线性变换的本质（30分钟）

**核心问题：** 神经网络在做什么？

**答案：连续的矩阵乘法 = 连续的空间变换！**

```
输入向量
   ↓
[线性层1: W1 @ x + b1] → 空间旋转/拉伸
   ↓
[激活层: σ(·)]        → 非线性弯曲
   ↓
[线性层2: W2 @ a1 + b2] → 再次变换空间
   ↓
   ... (重复多层)
   ↓
输出向量
```

**每个线性层的几何意义：**
- 旋转：改变方向
- 缩放：改变重要特征的权重
- 剪切：改变形状

**激活函数 σ 的几何意义：**
- ReLU(x) = max(0, x)：把负半轴"折叠"到0，弯曲空间
- 没有激活函数，多层线性 = 一层线性（矩阵乘法结合律）
- 非线性激活 = 打破线性，创造复杂形状的决策边界

---

### 1.5 特征值与特征向量（30分钟）

**定义：**
```
Ax = λx

A 是矩阵
x 是特征向量（方向不变）
λ 是特征值（缩放倍数）
```

**物理意义：** 沿特征向量方向，变换只是简单的缩放

**Python 计算：**
```python
A = np.array([[4, 2],
              [1, 3]])

eigenvalues, eigenvectors = np.linalg.eig(A)

print("特征值:", eigenvalues)
print("特征向量:\n", eigenvectors)
```

**应用：PCA（主成分分析）**
- 特征值 = 主成分的重要性
- 特征向量 = 主成分的方向
- 选择最大的 k 个特征值对应的特征向量 = 数据压缩

---

### 1.6 范数：距离的度量（15分钟）

**L1 范数（曼哈顿距离）：**
```python
norm_l1 = np.sum(np.abs(x))  # |x| + |y|
```

**L2 范数（欧氏距离）：**
```python
norm_l2 = np.linalg.norm(x)  # √(x² + y²)
```

**为什么重要？**
- MSE Loss = L2 范数的平方
- L1 正则化 → 产生稀疏解（特征选择）
- L2 正则化 → 防止权重过大（权重衰减）

---

## 二、视频资源

**必看：** 3Blue1Brown《线性代数的本质》

| 集数 | 内容 | 时长 |
|------|------|------|
| 第1集 | 向量究竟是什么 | 9min |
| 第2集 | 线性组合、张成与基 | 10min |
| 第3集 | 矩阵与线性变换 | 12min |
| 第4集 | 矩阵乘法 | 12min |
| 第5集 | 行列式 | 13min |
| 第6集 | 逆矩阵 | 12min |
| 第7集 | 点积与对偶性 | 13min |
| 第8集 | 特征向量 | 12min |

合集链接：https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab

---

## 三、课堂练习

### 练习 1：向量运算
```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# 计算：
# 1. a + b
# 2. 3 * a
# 3. a · b（点积）
# 4. a 与 b 的夹角（用 arccos）

# 验证：
# |a| * |b| * cos(θ) = a · b
```

### 练习 2：矩阵乘法
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# 计算 A @ B
# 手算验证，再用 Python 检查
```

### 练习 3：空间变换可视化
```python
import matplotlib.pyplot as plt
import numpy as np

# 创建一个心形
theta = np.linspace(0, 2*np.pi, 100)
x = 16 * np.sin(theta)**3
y = 13 * np.cos(theta) - 5*np.cos(2*theta) - 2*np.cos(3*theta) - np.cos(4*theta)
points = np.vstack([x, y])

# 旋转 45 度
theta_rot = np.radians(45)
R = np.array([[np.cos(theta_rot), -np.sin(theta_rot)],
              [np.sin(theta_rot),  np.cos(theta_rot)]])
rotated = R @ points

# 拉伸（x 放大 2 倍，y 缩小到 0.5 倍）
S = np.array([[2, 0], [0, 0.5]])
stretched = S @ points

# 可视化
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].plot(points[0], points[1], 'r-')
axes[0].set_title('Original Heart')
axes[0].axis('equal')

axes[1].plot(rotated[0], rotated[1], 'g-')
axes[1].set_title('Rotated 45°')
axes[1].axis('equal')

axes[2].plot(stretched[0], stretched[1], 'b-')
axes[2].set_title('Stretched')
axes[2].axis('equal')

plt.tight_layout()
plt.show()
```

### 练习 4：神经网络的一层
```python
import numpy as np

# 模拟一个神经网络层
# 输入：3维向量
# 输出：2维向量
# 权重：2x3 矩阵
# 偏置：2维向量

W = np.random.randn(2, 3)
b = np.random.randn(2)

x = np.array([1.0, 2.0, 3.0])  # 输入

z = W @ x + b  # 线性变换
print("线性变换结果:", z)

# ReLU 激活
a = np.maximum(0, z)  # ReLU
print("ReLU 激活后:", a)
```

---

## 四、关键知识点检查清单

```
□ 理解向量的几何意义
□ 掌握向量点积（Dot Product）
□ 掌握矩阵乘法规则（维度匹配）
□ 区分 A*B（逐元素）vs A@B（矩阵乘法）
□ 理解矩阵 = 空间变换
□ 理解旋转矩阵 / 缩放矩阵 / 剪切矩阵
□ 理解神经网络 = 连续的线性变换 + 非线性激活
□ 理解激活函数的弯曲空间作用
□ 理解特征值/特征向量的几何意义
□ 掌握 L1 / L2 范数
□ 能用 NumPy 实现基础矩阵运算
```

---

## 五、延伸阅读

| 内容 | 链接 |
|------|------|
| MIT 18.06 线性代数 | https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/ |
| 特征值可视化 | https://setosa.io/ev/eigenvectors-and-eigenvalues/ |
| 矩阵乘法可视化 | https://matrixmultiplication.xyz/ |

---

## 六、下一课预告

**第3课：概率与统计**

- 概率基础（条件概率 / 贝叶斯）
- 常见概率分布
- 期望值与方差
- 最大似然估计（MLE）
- 交叉熵与信息熵

---

_整理：小爪 🐾_
