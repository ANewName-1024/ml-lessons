# 第1课：微积分基础（2.5小时）

> 课时：2.5小时  
> 教学目标：理解导数、偏导数、梯度，为机器学习数学基础打牢

---

## 一、教学内容

### 1.1 预备知识：函数与极限（20分钟）

**讲解要点：**
- 函数：输入 → 输出，用 `f(x)` 表示
- 极限：x 趋近于某个值时，f(x) 趋近于什么
- 连续性：极限值 = 函数值

**生活类比：** 把函数想象成一台机器，输入原材料（x），输出产品（y）

---

### 1.2 导数（40分钟）

**讲解要点：**

```
导数 = 瞬时变化率 = 切线斜率
```

**数学定义：**
```
f'(x) = lim(h→0) [f(x+h) - f(x)] / h
```

**几何意义：** 曲线上某一点的切线斜率

**物理意义：** 速度 = 位移的导数，加速度 = 速度的导数

**基本求导法则：**
```
常数：      (c)' = 0
幂函数：    (xⁿ)' = nxⁿ⁻¹
乘法：      (fg)' = f'g + fg'
除法：      (f/g)' = (f'g - fg') / g²
链式法则：  (f(g(x)))' = f'(g) · g'(x)    ★重要★
```

**练习题：**
```
求导：f(x) = x³ + 2x² - 5x + 3
求导：f(x) = sin(x) · eˣ
求导：f(x) = (x² + 1)⁵
```

---

### 1.3 偏导数（30分钟）

**引入：** 一元函数只有一个自变量，现实问题往往是多元的

**例子：** 房价不仅取决于面积，还取决于地段、楼层、装修......

**偏导数定义：**
```
∂f/∂x = lim(h→0) [f(x+h, y) - f(x, y)] / h
```
把其他变量当作常数，只对 x 求导

**几何意义：** 在多维空间中，沿 x 方向的变化率（想象山岳的坡度）

---

### 1.4 梯度（30分钟）

**核心概念，必须彻底理解！**

```
梯度 ▽f = (∂f/∂x, ∂f/∂y, ∂f/∂z, ...)
```

**关键性质：**
1. 梯度是一个**向量**
2. 梯度指向**函数增长最快的方向**
3. 梯度的模（长度）代表**增长速率**
4. 沿梯度反方向，函数下降最快 → **梯度下降法！**

**梯度下降法直观：**
```
想象你站在山顶，要最快下山。
每一步都沿着最陡的下坡方向走。
→ 这就是梯度下降！
```

**数学表达：**
```
x_new = x_old - α · ▽f(x_old)

其中 α = 学习率（step size）
```

**三种情况图示：**
- 局部最小值（Local Minimum）
- 局部最大值（Local Maximum）
- 鞍点（Saddle Point）

---

### 1.5 链式法则详解（30分钟）

**为什么链式法则重要？** 神经网络反向传播的核心！

**单变量链式法则：**
```
y = f(g(x))
dy/dx = (df/dg) · (dg/dx)
```

**多变量链式法则：**
```
z = f(u, v)
u = g(x)
v = h(x)
dz/dx = (∂z/∂u) · (du/dx) + (∂z/∂v) · (dv/dx)
```

**神经网络例子：**
```
Loss = f(w2 · a1)
a1 = σ(w1 · x)

∂Loss/∂w1 = (∂Loss/∂a1) · (∂a1/∂w1)
           = (∂Loss/∂a1) · (σ'(w1·x) · x)
```

---

## 二、视频资源

**必看：** 3Blue1Brown《微积分的本质》

| 集数 | 内容 | 时长 | 链接 |
|------|------|------|------|
| 第1集 | 概述：两个哲学问题 | 8min | https://www.youtube.com/watch?v=Wl5jSGHy4F8 |
| 第2集 | 导数直观理解 | 10min | https://www.youtube.com/watch?v=YG15m2VwSjA |
| 第3集 | 链式法则 | 10min | https://www.youtube.com/watch?v=YG15m2VwSjA |
| 第4集 | 积分 | 12min | https://www.youtube.com/watch?v=YG15m2VwSjA |

---

## 三、课堂练习

### 练习 1：基础求导
```python
# 用 Python sympy 验证你的求导结果
from sympy import symbols, diff

x = symbols('x')

# 例：f(x) = x³ + 2x² - 5x + 3
f = x**3 + 2*x**2 - 5*x + 3
print(diff(f, x))  # 输出: 3*x**2 + 4*x - 5
```

**作业：**
```python
# 1. 求 f(x) = (x² + 1)⁵ 的导数
# 2. 求 f(x) = sin(x) * cos(x) 的导数
# 3. 求 f(x) = e^(x²) 的导数
```

### 练习 2：梯度计算
```python
# 计算函数 f(x,y) = x² + y² 在点 (3,4) 的梯度
import numpy as np

def f(x, y):
    return x**2 + y**2

def gradient(x, y, h=0.0001):
    df_dx = (f(x+h, y) - f(x, y)) / h
    df_dy = (f(x, y+h) - f(x, y)) / h
    return np.array([df_dx, df_dy])

print(gradient(3, 4))  # 应该是 [6, 8]
```

### 练习 3：梯度下降
```python
# 用梯度下降求 f(x) = x² 的最小值
import numpy as np

def gradient_descent(learning_rate=0.1, n_iterations=50):
    x = 10  # 初始值（随便选）
    history = [x]
    
    for i in range(n_iterations):
        grad = 2 * x  # f(x)=x² 的导数是 2x
        x = x - learning_rate * grad
        history.append(x)
    
    return x, history

x_opt, history = gradient_descent()
print(f"最优解: x = {x_opt:.6f}")  # 应该是 0
print(f"最优值: f(x) = {x_opt**2:.10f}")  # 应该是 0
```

---

## 四、关键知识点检查清单

```
□ 理解导数的几何意义（切线斜率）
□ 掌握基本求导公式
□ 熟练运用链式法则
□ 理解偏导数的概念
□ 理解梯度的定义和物理意义
□ 理解梯度指向增长最快方向
□ 掌握梯度下降法公式 x_new = x_old - α·▽f
□ 理解学习率 α 的作用
□ 能用 Python 计算简单函数的梯度
□ 能用 Python 实现基础梯度下降
```

---

## 五、延伸阅读

| 内容 | 链接 |
|------|------|
| Khan Academy 导数 | https://www.khanacademy.org/math/ap-calculus-ab/ab-derivative-intro |
| 3Blue1Brown 合集 | https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr |
| 梯度下降可视化 | https://developers.google.com/machine-learning/crash-course/fitter/gradient-descent |

---

## 六、下一课预告

**第2课：线性代数基础**

- 向量与矩阵
- 矩阵运算
- 特征值与特征向量
- 空间变换
- 线性代数在神经网络中的作用

---

_整理：小爪 🐾_
