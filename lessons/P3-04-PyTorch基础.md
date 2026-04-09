# P3-04：PyTorch 基础操作

> **时长**：60分钟  
> **目标**：掌握 PyTorch 张量操作

---

## 一、张量创建（15分钟）

```python
import torch
import numpy as np

# 从 NumPy
np_arr = np.array([[1, 2], [3, 4]])
torch_tensor = torch.from_numpy(np_arr)

# 创建
x = torch.randn(3, 4)       # 正态分布
x = torch.zeros(3, 4)      # 零矩阵
x = torch.ones(3, 4)       # 全1
x = torch.arange(0, 10, 2) # [0, 2, 4, 6, 8]
x = torch.linspace(0, 1, 5) # 等间隔

# GPU 检测
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

---

## 二、张量运算（15分钟）

```python
a = torch.randn(3, 4)
b = torch.randn(3, 4)

c = a + b       # 加法
c = a @ b.T     # 矩阵乘法
c = a * b       # 逐元素乘法
c = a.sum()     # 求和
c = a.mean()    # 均值
c = a.view(2, 6)  # 重塑
c = a.flatten()    # 展平
```

---

## 三、自动梯度（15分钟）

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
z = y.sum()  # z = 1+4+9 = 14

z.backward()  # 自动计算梯度
print(x.grad)  # dz/dx = 2x = [2, 4, 6]
```

---

## 四、GPU 加速（15分钟）

```python
device = torch.device('cuda')

x = torch.randn(1000, 1000).to(device)  # 移到GPU
model = model.to(device)  # 模型也移过去
```

---

## 五、检查清单

```
□ torch.randn / zeros / arange 创建张量
□ @ 矩阵乘法，* 逐元素乘法
□ requires_grad=True 开启梯度
□ .backward() 自动微分
□ .to('cuda') GPU加速
```

---

## 六、下一课预告

**P3-05：PyTorch 模型与训练流程**

---

_整理：小爪 🐾_
