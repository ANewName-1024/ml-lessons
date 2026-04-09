# P1-06：NumPy 广播与高级操作

> **时长**：60分钟  
> **目标**：掌握广播机制，理解 NumPy 高级操作

---

## 一、广播机制（25分钟）

**NumPy 最强大的特性！**

```python
import numpy as np

# 标量 + 数组
a = np.array([1, 2, 3])
b = 10
print(a + b)  # [11 12 13] — 标量自动"广播"到数组

# 1D + 2D
A = np.array([[1, 2, 3],
              [4, 5, 6]])  # (2,3)
B = np.array([10, 20, 30])   # (3,) → 自动广播成 (2,3)
print(A + B)
# [[11 22 33]
#  [14 25 36]]
```

**图解广播：**
```
A shape: (2, 3)
B shape:     (3,)
             ↓ 广播
      (2, 3)
```

```python
# 行向量 + 列向量
row = np.array([1, 2, 3])       # (3,)
col = np.array([[10], [20]])       # (2,1) → 广播成 (2,3)
print(row + col)
# [[11 12 13]
#  [21 22 23]]
```

---

## 二、广播规则（10分钟）

**规则：从小维度向右对齐，维度为1的自动复制**

```python
# 不能广播的情况
A = np.ones((3, 4))  # (3, 4)
B = np.ones((2, 3))   # (2, 3) — 维度不兼容
# A + B  # ValueError!
```

**维度规则：**
```
形状相同 → 直接运算
维度为1 → 自动复制扩展
维度不同且都不为1 → 报错
```

---

## 三、重塑操作（15分钟）

```python
a = np.arange(12)

a.reshape(3, 4)   # 重塑 (12,) → (3, 4)
a.reshape(2, -1)   # -1 自动计算 (2, 6)
a.flatten()         # 展平为一维
a.T                 # 转置

# 交换轴
b = np.arange(24).reshape(2, 3, 4)  # (2, 3, 4)
b.transpose(2, 0, 1).shape  # (4, 2, 3)

# squeeze：删除大小为1的维度
c = np.zeros((1, 3, 1, 4))
c.squeeze().shape  # (3, 4)
```

---

## 四、拼接与分割（10分钟）

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# 拼接
np.concatenate([a, b])      # [1 2 3 4 5 6]
np.hstack([a, b])         # 水平拼接
np.vstack([a, b])         # 垂直拼接

# 分割
arr = np.arange(10)
np.split(arr, [3, 7])    # [0,1,2] [3,4,5,6] [7,8,9]
```

---

## 五、常用函数速查（5分钟）

```python
a = np.array([1, 2, 3, 4, 5])

np.sqrt(a)    # 平方根
np.exp(a)     # e^a
np.log(a)     # ln(a)
np.abs(a)     # 绝对值
np.round(a, 1) # 四舍五入
np.sort(a)    # 排序
np.unique(a)  # 去重
```

---

## 六、检查清单

```
□ 理解广播：小维度自动扩展
□ 会用 reshape / flatten / T
□ 会拼接和分割数组
□ 知道 np.concatenate vs hstack vs vstack
```

---

## 七、下一课预告

**P1-07：Pandas 数据清洗与探索**
- Series 与 DataFrame
- 数据选择与过滤
- 缺失值处理

---

_整理：小爪 🐾_
