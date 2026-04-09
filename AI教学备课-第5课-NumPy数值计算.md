# 第5课：NumPy 数值计算（2.5小时）

> 课时：2.5小时  
> 教学目标：掌握 NumPy 向量运算，理解广播机制，为机器学习打基础

---

## 一、教学内容

### 1.1 为什么需要 NumPy（10分钟）

**纯 Python 慢在哪？**
```python
import time

# Python 循环
start = time.time()
result = 0
for i in range(1000000):
    result += i**2
print(f"Python循环: {time.time()-start:.3f}s")

# NumPy
import numpy as np
start = time.time()
arr = np.arange(1000000)
result = np.sum(arr**2)
print(f"NumPy: {time.time()-start:.3f}s")

# NumPy 快 50-100 倍！
```

**NumPy 核心：连续的内存块 + SIMD 指令 + 无类型检查开销**

---

### 1.2 数组创建（20分钟）

```python
import numpy as np

# 从列表创建
a = np.array([1, 2, 3, 4, 5])

# 常用创建函数
np.arange(10)        # [0,1,2,3,4,5,6,7,8,9]
np.arange(1, 10, 2)  # [1,3,5,7,9]  (起始, 结束, 步长)
np.linspace(0, 1, 5) # [0., 0.25, 0.5, 0.75, 1.] (等间隔)
np.zeros(5)           # [0., 0., 0., 0., 0.]
np.zeros((3, 4))     # 3x4 零矩阵
np.ones(5)            # [1., 1., 1., 1., 1.]
np.full(5, 99)       # [99, 99, 99, 99, 99]
np.eye(3)            # 3x3 单位矩阵
np.diag([1, 2, 3])  # 对角矩阵

# 随机数组
np.random.rand(3, 4)           # 均匀分布 [0,1)
np.random.randn(100)           # 标准正态分布 N(0,1)
np.random.randint(0, 10, 5)  # 随机整数 [0,10)
np.random.normal(170, 10, 100) # 均值170，标准差10
np.random.seed(42)             # 固定随机种子
```

---

### 1.3 数组属性（10分钟）

```python
a = np.arange(12).reshape(3, 4)

print(a.ndim)       # 维度数：2
print(a.shape)      # 形状：(3, 4)
print(a.size)       # 元素总数：12
print(a.dtype)      # 数据类型：int64
print(a.itemsize)   # 每个元素字节数：8
print(a.nbytes)     # 总字节数：96
```

---

### 1.4 数组索引与切片（30分钟）

```python
a = np.arange(20).reshape(4, 5)

print(a)
# [[ 0  1  2  3  4]
#  [ 5  6  7  8  9]
#  [10 11 12 13 14]
#  [15 16 17 18 19]]

# 基本索引
a[0]        # 第一行
a[0, 2]     # 第一行第三列 → 2
a[-1]       # 最后一行

# 切片
a[1:3]      # 第2-3行
a[:, 2]     # 第三列
a[1:3, 2:4] # 子矩阵

# 步长切片
a[::2]      # 隔行取
a[::-1]     # 翻转

# 布尔索引（重要！）
condition = a > 10
print(a[condition])      # 满足条件的元素

# 布尔索引用于赋值
a[a > 10] = 0  # 大于10的变成0

# Fancy indexing（花式索引）
indices = [0, 2, 3]
print(a[indices])  # 取第0,2,3行
```

---

### 1.5 向量运算（40分钟）

```python
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

# 加减乘除（逐元素运算）
print(a + b)      # [11, 22, 33, 44, 55]
print(a - b)      # [-9, -18, -27, -36, -45]
print(a * b)      # [10, 40, 90, 160, 250]  ← 注意：这是逐元素乘法！
print(a / b)      # [0.1, 0.1, 0.1, 0.1, 0.1]

# 标量运算
print(a * 2)      # [2, 4, 6, 8, 10]
print(a ** 2)     # [1, 4, 9, 16, 25]
print(np.sqrt(a)) # [1., 1.414, 1.732, 2., 2.236]

# 比较运算（返回布尔数组）
print(a > 2)      # [False, False, True, True, True]

# 聚合函数
print(a.sum())    # 15
print(a.mean())    # 3.0
print(a.std())    # 标准差
print(a.max())    # 5
print(a.min())    # 1
print(np.median(a)) # 中位数

# 沿轴运算
b = np.arange(12).reshape(3, 4)
print(b.sum(axis=0))   # 沿列求和 → [12, 15, 18, 21]
print(b.sum(axis=1))   # 沿行求和 → [6, 22, 38]
```

---

### 1.6 矩阵乘法（30分钟）

**这是深度学习最核心的运算！**

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# 逐元素乘法（≠ 矩阵乘法）
print(A * B)
# [[ 5, 12]
#  [21, 32]]

# 矩阵乘法（正确方式）
C = A @ B                 # 推荐写法
C = np.matmul(A, B)      # 显式函数
C = A.dot(B)             # 老写法

print(C)
# [[19, 22]
#  [43, 50]]

# 手算验证：
# C[0,0] = 1*5 + 2*7 = 5 + 14 = 19 ✓
# C[1,1] = 3*6 + 4*8 = 18 + 32 = 50 ✓

# 维度必须匹配！
# (m,n) @ (n,p) = (m,p)
```

---

### 1.7 广播机制（30分钟）

**NumPy 最强大的特性之一！**

```python
# 规则：小维度数组"广播"到大维度

# 例1：一维 + 二维
a = np.array([[1, 2, 3],
              [4, 5, 6]])  # (2,3)

b = np.array([10, 20, 30])  # (3,) → 广播成 (2,3)

print(a + b)
# [[11, 22, 33]
#  [14, 25, 36]]

# 例2：行向量 + 列向量
row = np.array([1, 2, 3])      # (3,)
col = np.array([[10], [20]])   # (2,1) → 广播成 (2,3)

print(row + col)
# [[11, 12, 13]
#  [21, 22, 23]]

# 例3：标量广播
a = np.array([[1, 2], [3, 4]])
print(a + 10)  # 每个元素+10
# [[11, 12]
#  [13, 14]]

# 例4：神经网络中的广播
# 输入 (batch_size, 256) + 偏置 (256,) → 自动广播
```

**广播图示：**
```
A shape: (3, 4)    广播到 (3, 4)
B shape:     (4,) →

     B: [b1, b2, b3, b4]
            ↓
A: [[a11, a12, a13, a14],
    [a21, a22, a23, a24],
    [a31, a32, a33, a34]]
```

---

### 1.8 常用函数速查（20分钟）

```python
a = np.array([1, 2, 3, 4, 5])

# 三角函数
np.sin(a), np.cos(a), np.tan(a)

# 指数对数
np.exp(a)        # e^a
np.log(a)        # ln(a)
np.log2(a)       # log₂(a)
np.log10(a)      # log₁₀(a)

# 排序
np.sort(a)       # 返回排序结果
np.argsort(a)    # 返回排序索引

# 去重
np.unique(a)     # 去重并排序
np.unique(a, return_counts=True)  # 也返回出现次数

# 拼接
np.concatenate([a, b])           # 沿现有轴
np.vstack([a, b])                # 垂直拼接
np.hstack([a, b])                # 水平拼接

# 重塑
a.reshape(2, 3)    # 改变形状
a.flatten()        # 展平为一维
a.T                 # 转置
```

---

## 二、课堂练习

### 练习 1：矩阵运算基础
```python
import numpy as np

# 创建两个 3x3 矩阵 A 和 B
A = np.random.randint(1, 10, (3, 3))
B = np.random.randint(1, 10, (3, 3))

# 计算：3A + 2B
result = 3 * A + 2 * B
print(result)

# 计算：A @ B（矩阵乘法）
product = A @ B
print(product)

# 计算：A 的逆矩阵（如果存在）
try:
    inv_A = np.linalg.inv(A)
    print(inv_A)
except:
    print("矩阵不可逆")
```

### 练习 2：实现 softmax
```python
def softmax(x):
    """将任意实数向量转换为概率分布"""
    x = np.array(x)
    # 你的代码：
    # 1. 减去最大值（防止数值溢出）
    # 2. 计算 exp
    # 3. 归一化
    
# 验证：输出应该是概率分布（和为1）
scores = [3.0, 1.0, 0.2]
probs = softmax(scores)
print(probs)  # 应该接近 [0.836, 0.113, 0.051]
print(sum(probs))  # 应该接近 1.0
```

### 练习 3：手写数字识别（MLP前向传播）
```python
import numpy as np

# 模拟一个单层神经网络
# 输入：784维（28x28图片展平）
# 输出：10维（数字0-9的得分）

np.random.seed(42)

# 权重初始化（Xavier初始化）
W = np.random.randn(784, 10) * np.sqrt(2.0 / 784)
b = np.zeros(10)

# 模拟一张图片（随机像素）
x = np.random.randn(784)

# 前向传播
z = x @ W + b  # 线性变换
exp_z = np.exp(z - np.max(z))  # 数值稳定化
probs = exp_z / np.sum(exp_z)  # softmax

print(f"最大概率类别: {np.argmax(probs)}")
print(f"概率分布: {probs}")
print(f"概率和: {np.sum(probs)}")
```

### 练习 4：图像卷积（NumPy实现）
```python
import numpy as np

# 简单的 3x3 卷积核
kernel = np.array([[1, 0, -1],
                   [2, 0, -2],
                   [1, 0, -1]])

# 模拟 5x5 图像
image = np.random.randn(5, 5)

# 手动卷积（valid模式）
def conv2d(image, kernel):
    kh, kw = kernel.shape
    ih, iw = image.shape
    
    out_h = ih - kh + 1
    out_w = iw - kw + 1
    
    output = np.zeros((out_h, out_w))
    
    for i in range(out_h):
        for j in range(out_w):
            output[i, j] = np.sum(image[i:i+kh, j:j+kw] * kernel)
    
    return output

result = conv2d(image, kernel)
print(f"卷积结果形状: {result.shape}")  # (3, 3)
```

---

## 三、关键函数速查表

```
【创建】
arange(start,stop,step)    # 等差数组
linspace(start,stop,num)   # 等间隔数组
zeros(shape) / ones(shape) # 零/一数组
random.rand/shape/randn    # 随机数组
eye(n)                      # 单位矩阵
diag([...])                 # 对角矩阵

【属性】
shape / ndim / size / dtype

【索引】
arr[i]          # 单个元素
arr[i:j]        # 切片
arr[cond]       # 布尔索引
arr[[i,j,k]]    # 花式索引

【运算】
+ - * /         # 逐元素运算
@ / matmul     # 矩阵乘法
.sum/.mean/.std/.max/.min  # 聚合

【变换】
reshape / flatten / T
concatenate / vstack / hstack
```

---

## 四、下一课预告

**第6课：Pandas 数据处理**

- Series 与 DataFrame
- 数据读取与清洗
- 缺失值处理
- 分组聚合
- 数据可视化

---

_整理：小爪 🐾_
