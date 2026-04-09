# P1-05：NumPy 向量与矩阵运算

> **时长**：90分钟  
> **目标**：掌握 NumPy 数组创建和向量运算

---

## 一、为什么需要 NumPy（5分钟）

```python
import numpy as np
import time

# Python 循环 vs NumPy
n = 1_000_000
start = time.time()
result = sum(i**2 for i in range(n))
print(f"Python: {time.time()-start:.3f}s")

start = time.time()
arr = np.arange(n)
result = np.sum(arr**2)
print(f"NumPy: {time.time()-start:.3f}s")
# NumPy 快 50-100 倍！
```

---

## 二、数组创建（15分钟）

```python
import numpy as np

# 从列表创建
a = np.array([1, 2, 3, 4, 5])

# 常用创建函数
np.arange(10)        # [0 1 2 3 4 5 6 7 8 9]
np.arange(1, 10, 2)  # [1 3 5 7 9]
np.linspace(0, 1, 5)  # 等间隔5个数：[0.   0.25 0.5  0.75 1.  ]

# 特殊数组
np.zeros(5)           # 全0
np.zeros((3, 4))     # 3×4 零矩阵
np.ones(5)            # 全1
np.full(5, 99)       # 全部是99
np.eye(3)            # 3×3 单位矩阵

# 随机数组
np.random.rand(3, 4)          # 均匀分布 [0,1)
np.random.randn(100)           # 标准正态分布
np.random.randint(0, 10, 5)  # 随机整数 [0,10)
np.random.seed(42); np.random.rand(3)  # 固定种子
```

---

## 三、数组属性（5分钟）

```python
a = np.arange(12).reshape(3, 4)

print(a.ndim)       # 维度：2
print(a.shape)      # 形状：(3, 4)
print(a.size)       # 元素总数：12
print(a.dtype)      # 数据类型：int64
```

---

## 四、索引与切片（15分钟）

```python
a = np.arange(20).reshape(4, 5)

# 基本索引
a[0]        # 第1行
a[0, 2]     # 第1行第3列 → 2
a[-1]        # 最后一行

# 切片
a[1:3]      # 第2-3行
a[:, 2]     # 第3列
a[1:3, 2:4] # 子矩阵

# 布尔索引
print(a > 10)   # 返回布尔数组
print(a[a > 10])  # 满足条件的元素

# 花式索引
indices = [0, 2, 3]
print(a[indices])
```

---

## 五，向量运算（25分钟）

```python
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

# 加减乘除（逐元素）
print(a + b)   # [11 22 33 44 55]
print(a * b)   # [10 40 90 160 250] ← 注意：这是逐元素乘法！

# 矩阵乘法（正确方式）
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
C = A @ B   # 矩阵乘法！
print(C)
# [[19 22]
#  [43 50]]
```

---

## 六、聚合函数（10分钟）

```python
a = np.arange(1, 6)  # [1 2 3 4 5]

print(a.sum())    # 15
print(a.mean())   # 3.0
print(a.std())    # 标准差
print(a.max())    # 5
print(a.min())    # 1

# 沿轴运算
b = np.arange(12).reshape(3, 4)
print(b.sum(axis=0))   # 沿列求和 → [12 15 18 21]
print(b.sum(axis=1))   # 沿行求和 → [6 22 38]
```

---

## 七、课堂练习（15分钟）

```python
import numpy as np

# 练习1：实现 softmax
def softmax(x):
    x = np.array(x, dtype=float)
    x -= np.max(x)  # 数值稳定化
    return np.exp(x) / np.sum(np.exp(x))

scores = [3.0, 1.0, 0.2]
probs = softmax(scores)
print(f"概率分布: {probs}")
print(f"和为1: {np.isclose(probs.sum(), 1.0)}")

# 练习2：矩阵乘法验证
A = np.random.randn(3, 4)
B = np.random.randn(4, 2)
C = A @ B
print(f"形状验证: {A.shape} @ {B.shape} = {C.shape}")
```

---

## 八、检查清单

```
□ 会创建数组（arange/zeros/ones/rand）
□ 掌握索引和切片
□ 区分 a*b（逐元素）vs A@B（矩阵乘法）
□ 会用 sum/mean/max 等聚合函数
```

---

## 九、下一课预告

**P1-06：NumPy 广播与高级操作**
- 广播机制
- 重塑与拼接
- 常用函数速查

---

_整理：小爪 🐾_
