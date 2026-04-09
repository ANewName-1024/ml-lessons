# 第3课：概率与统计（4小时）

> 课时：4小时  
> 教学目标：理解概率基础、分布、贝叶斯推断，以及交叉熵的核心概念

---

## 一、教学内容

### 1.1 概率基础（45分钟）

**基本概念：**
```
P(A) = 有利事件数 / 所有可能事件数
```

**掷骰子：** P(掷出6) = 1/6

**抛硬币：** P(正面) = 1/2

**对立事件：** P(不是A) = 1 - P(A)

**条件概率：** P(A|B) = P(A∩B) / P(B)
- "在B发生的条件下，A发生的概率"

**独立性：** P(A∩B) = P(A) · P(B)

---

### 1.2 贝叶斯定理（45分钟）

**这是机器学习最重要的公式！**

```
P(A|B) = P(B|A) · P(A) / P(B)
```

**三个术语：**
- P(A) = **先验概率**（Prior）- 我们已有的信念
- P(A|B) = **后验概率**（Posterior）- 看到证据B后的更新概率
- P(B|A) = **似然**（Likelihood）- 如果A为真，B出现的概率

**例子：垃圾邮件分类**

```
已知：
- P(垃圾邮件) = 0.6
- P(包含"免费"|垃圾邮件) = 0.8
- P(包含"免费") = 0.3

求：收到包含"免费"的邮件，它是垃圾邮件的概率？

P(垃圾邮件|"免费") = P("免费"|垃圾邮件) · P(垃圾邮件) / P("免费")
                      = 0.8 × 0.6 / 0.3
                      = 1.6  ← 不对！

重新计算：
P("免费") = P("免费"|垃圾)·P(垃圾) + P("免费"|正常)·P(正常)
           = 0.8×0.6 + 0.1×0.4 = 0.48 + 0.04 = 0.52

P(垃圾|"免费") = 0.8×0.6 / 0.52 = 0.923 ≈ 92.3%
```

**Python 实现：**
```python
def bayes(prior_A, likelihood_B_given_A, marginal_B):
    posterior = likelihood_B_given_A * prior_A / marginal_B
    return posterior

# 垃圾邮件例子
P_spam = 0.6
P_free_given_spam = 0.8
P_free = 0.52  # 需要计算联合概率

P_spam_given_free = bayes(P_spam, P_free_given_spam, P_free)
print(f"P(垃圾|"免费") = {P_spam_given_free:.3f}")  # 0.923
```

---

### 1.3 常见概率分布（60分钟）

**离散分布：**

| 分布 | 公式 | 应用场景 |
|------|------|----------|
| 伯努利 | P(X=1)=p, P(X=0)=1-p | 抛硬币 |
| 二项分布 | C(n,k)p^k(1-p)^(n-k) | n次抛硬币中k次正面 |
| 泊松分布 | λ^k·e^(-λ) / k! | 单位时间内事件发生次数 |

**连续分布：**

| 分布 | 公式 | 应用场景 |
|------|------|----------|
| 均匀分布 | U(a,b) | 随机初始化 |
| 正态分布 | N(μ,σ²) | 权重初始化、噪声建模 |
| 指数分布 | λe^(-λx) | 等待时间 |

**正态分布（最重要）：**
```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

x = np.linspace(-5, 5, 100)

# 不同参数的正态分布
for mu, sigma, name in [(0, 1, 'N(0,1)'), (0, 0.5, 'N(0,0.5)'), (1, 1, 'N(1,1)')]:
    y = stats.norm.pdf(x, mu, sigma)
    plt.plot(x, y, label=name)

plt.xlabel('x')
plt.ylabel('概率密度')
plt.title('正态分布')
plt.legend()
plt.grid()
plt.show()

# 68-95-99.7 法则
# 68%: μ±1σ
# 95%: μ±2σ
# 99.7%: μ±3σ
```

---

### 1.4 期望、方差、协方差（45分钟）

**期望（均值）：**
```python
# 离散
E[X] = Σ x · P(X=x)

# 连续
E[X] = ∫ x · f(x) dx

# Python
import numpy as np
data = [1, 2, 3, 4, 5]
mean = np.mean(data)  # 3.0
```

**方差：** 数据的离散程度
```python
var = np.var(data, ddof=0)  # 总体方差
var = np.var(data, ddof=1)  # 样本方差
```

**标准差：** 方差的平方根，与原数据同单位
```python
std = np.std(data)
```

**协方差：** 两个变量一起变化的程度
```python
cov = np.cov(x, y)  # 2x2 协方差矩阵
# 正协方差 → 同向变化
# 负协方差 → 反向变化
```

**协方差矩阵的意义：**
```python
# 二维高斯分布的协方差矩阵决定形状
# [[σ²x,  σxy],
#  [σxy,  σ²y]]
```

---

### 1.5 最大似然估计 MLE（30分钟）

**核心思想：** 找到使观测数据出现概率最大的参数

**例子：估计硬币的公平性**
```python
# 抛10次硬币，7次正面，3次反面
# 求使这个结果最可能出现的 p（正面概率）是多少？

from scipy.optimize import minimize_scalar

def neg_log_likelihood(p, n_heads=7, n_total=10):
    """负对数似然"""
    return - (n_heads * np.log(p) + (n_total - n_heads) * np.log(1-p))

result = minimize_scalar(neg_log_likelihood, bounds=(0.01, 0.99))
p_estimate = result.x

print(f"最大似然估计: p = {p_estimate:.3f}")  # ≈ 0.7
```

**在机器学习中的意义：**
- 线性回归的 MSE = 高斯噪声假设下的 MLE
- 逻辑回归的交叉熵 = 伯努利假设下的 MLE
- **MSE = MLE（高斯噪声）** 的数学证明在西瓜书中有

---

### 1.6 交叉熵与信息熵（45分钟）

**信息熵（Entropy）：**
```
H(X) = -Σ P(x) · log₂ P(x)

衡量随机变量的不确定性
```

```python
def entropy(p):
    """计算熵"""
    p = np.array(p)
    # 避免 log(0)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

# 硬币：P(正)=P(负)=0.5
print(entropy([0.5, 0.5]))      # 1.0 bit（最大不确定性）

# 极端：P(正)=1, P(负)=0
print(entropy([1.0, 0.0]))      # 0.0 bit（完全确定）
```

**交叉熵：**
```
H(P,Q) = -Σ P(x) · log Q(x)

P = 真实分布
Q = 预测分布
```

**在分类问题中：**
```python
# 真实标签：[1, 0, 0]  ← 类别1
# 预测概率：[0.7, 0.2, 0.1]

def cross_entropy(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # clip 避免 log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.sum(y_true * np.log(y_pred))

# 二分类交叉熵
y_true = np.array([1])
y_pred = np.array([0.7])
print(cross_entropy(y_true, y_pred))  # -log(0.7) ≈ 0.357
```

**为什么交叉熵比 MSE 更适合分类？**
1. 梯度更稳定（MSE 对小概率区域梯度接近0，梯度消失）
2. 收敛更快

**KL 散度（相对熵）：**
```
D_KL(P||Q) = H(P,Q) - H(P)
            = Σ P(x) · log(P(x)/Q(x))
```

---

## 二、视频资源

| 课程 | 链接 |
|------|------|
| StatQuest 统计学基础 | https://statquest.org/ |
| Khan Academy 概率 | https://www.khanacademy.org/math/probability |
| 3Blue1Brown 信息熵 | https://www.youtube.com/watch?v=2sY7T4Rn81c |

---

## 三、课堂练习

### 练习 1：贝叶斯定理
```python
# 医疗检测问题
# 某疾病患病率为 1%
# 检测准确率：患病者 99% 阳性，健康者 99% 阴性
# 问：检测为阳性时，真正患病的概率？

# P(疾病) = 0.01
# P(阳性|疾病) = 0.99
# P(阴性|健康) = 0.99 → P(阳性|健康) = 0.01

P_disease = 0.01
P_positive_given_disease = 0.99
P_positive_given_healthy = 0.01
P_healthy = 0.99

# 用全概率公式计算 P(阳性)
P_positive = P_positive_given_disease * P_disease + P_positive_given_healthy * P_healthy

# 贝叶斯
P_disease_given_positive = P_positive_given_disease * P_disease / P_positive
print(f"P(疾病|阳性) = {P_disease_given_positive:.4f}")  # ≈ 0.497
```

### 练习 2：正态分布
```python
from scipy import stats
import numpy as np

# 某考试成绩服从 N(70, 100)（均值70，标准差10）
mu, sigma = 70, 10

# 求及格（≥60）的概率
prob_pass = 1 - stats.norm.cdf(60, mu, sigma)
print(f"及格率: {prob_pass:.2%}")

# 求前10%的学生需要考多少分
threshold = stats.norm.ppf(0.9, mu, sigma)  # ppf = 百分位点函数
print(f"前10%分数线: {threshold:.1f}")
```

### 练习 3：手写数字识别中的交叉熵
```python
# 真实标签：[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]（数字3）
# 模型预测：[0.05, 0.1, 0.05, 0.6, 0.05, 0.05, 0.05, 0.02, 0.03, 0.05]

y_true = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
y_pred = np.array([0.05, 0.1, 0.05, 0.6, 0.05, 0.05, 0.05, 0.02, 0.03, 0.05])

# 计算交叉熵
y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
ce = -np.sum(y_true * np.log(y_pred))
print(f"交叉熵: {ce:.4f}")  # ≈ 0.511

# 对比：如果是瞎猜 [0.1, 0.1, 0.1, 0.1, ...]
y_random = np.ones(10) / 10
ce_random = -np.sum(y_true * np.log(y_random))
print(f"随机猜测交叉熵: {ce_random:.4f}")  # ≈ 2.302
```

---

## 四、关键公式速记卡

```
【贝叶斯定理】
P(A|B) = P(B|A) · P(A) / P(B)

【全概率公式】
P(B) = Σ P(B|Aᵢ) · P(Aᵢ)

【信息熵】
H(X) = -Σ P(x) · log₂ P(x)

【交叉熵】
H(P,Q) = -Σ P(x) · log Q(x)

【KL 散度】
D_KL(P||Q) = H(P,Q) - H(P)

【期望 / 方差】
E[X] = Σ x·P(x)
Var(X) = E[(X-μ)²]
```

---

## 五、常见问题

| 问题 | 解答 |
|------|------|
| log 为什么用自然对数 ln？ | 机器学习中常用 e 为底，数学上等价 |
| 为什么交叉熵是 -Σ？ | 因为概率 <1，log <0，乘以 -1 得正 |
| P(x)=0 时 log(0) 怎么办？ | 在代码中 clip 到极小值如 1e-15 |

---

## 六、下一课预告

**第4课：Python 基础**

- 变量与数据类型
- 条件判断与循环
- 函数定义
- 列表与字典
- 文件读写

---

_整理：小爪 🐾_
