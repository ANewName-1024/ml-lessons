# 第14课：PyTorch 框架（3小时）

> 课时：3小时  
> 教学目标：掌握 PyTorch 开发流程，了解 GPU 加速

---

## 一、PyTorch vs NumPy（20分钟）

**PyTorch 的 Tensor ≈ NumPy 的 ndarray + GPU 支持 + 自动梯度**

```python
import torch
import numpy as np

# NumPy → PyTorch
np_array = np.array([[1, 2], [3, 4]])
torch_tensor = torch.from_numpy(np_array)

# PyTorch → NumPy
np_array_back = torch_tensor.numpy()

# 创建 Tensor
x = torch.randn(3, 4)        # 标准正态分布
x = torch.zeros(3, 4)        # 零矩阵
x = torch.ones(3, 4)          # 全1矩阵
x = torch.arange(0, 10, 2)    # [0, 2, 4, 6, 8]
x = torch.linspace(0, 1, 5)   # 等间隔
x = torch.rand(3, 4)          # 均匀分布 [0,1)
```

---

## 二、张量操作（30分钟）

```python
import torch

a = torch.randn(3, 4)
b = torch.randn(3, 4)

# 基本运算
c = a + b           # 加法
c = torch.add(a, b) # 同上
c = a * b           # 逐元素乘法
c = a @ b.T         # 矩阵乘法 (3,4) @ (4,3) → (3,3)
c = a.sum()         # 求和
c = a.mean()        # 均值
c = a.std()         # 标准差

# 形状变换
x = torch.randn(12)
x = x.view(3, 4)   # 重塑 (不复制数据)
x = x.reshape(3, 4) # 同上
x = x.flatten()     # 展平
x = x.squeeze()     # 删除维度=1的
x = x.unsqueeze(0)  # 添加维度

# 索引（与 NumPy 相同）
print(a[:, 1:3])    # 第1-2列
print(a[a > 0])     # 布尔索引

# GPU 检测
print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)  # cuda 或 cpu

# 移到 GPU
a_gpu = a.to(device)
```

---

## 三、自动微分（40分钟）

**PyTorch 的核心！自动计算梯度**

```python
import torch

# 创建需要梯度的张量
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

# 定义计算图
y = x ** 2           # y = x²
z = y.sum()         # z = Σx²

# 反向传播（自动计算梯度）
z.backward()

# 查看梯度
print(x.grad)  # dz/dx = 2x → [2, 4, 6]
```

**手动验证：**
```
y = x² = [1, 4, 9]
z = Σy = 14
dz/dx = 2x = [2, 4, 6] ✓
```

**复杂例子：**
```python
# 线性回归
x = torch.randn(100, 1)  # 输入
y = 3 * x + 2 + torch.randn(100, 1) * 0.1  # 真实关系 y = 3x + 2

w = torch.tensor([[0.0]], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)

optimizer = torch.optim.SGD([w, b], lr=0.1)

for epoch in range(100):
    # 前向传播
    y_pred = x @ w + b
    
    # 计算损失
    loss = ((y_pred - y) ** 2).mean()
    
    # 反向传播
    optimizer.zero_grad()  # 清零梯度
    loss.backward()        # 计算梯度
    
    # 更新参数
    optimizer.step()
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.4f}, w={w.item():.2f}, b={b.item():.2f}")
```

---

## 四、nn.Module 模型定义（30分钟）

**PyTorch 的标准模型定义方式**

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

model = MLP(input_size=784, hidden_size=256, output_size=10)

# 查看模型结构
print(model)

# 前向传播
x = torch.randn(32, 784)  # batch_size=32
output = model(x)
print(output.shape)  # [32, 10]
```

**更简洁的写法：**
```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        return self.net(x)
```

---

## 五、DataLoader（20分钟）

**批量加载数据，支持 shuffle 和并行加载**

```python
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 创建数据集
dataset = MyDataset(X_train, y_train)

# DataLoader
loader = DataLoader(
    dataset,
    batch_size=32,      # 每批32个样本
    shuffle=True,       # 训练时打乱
    num_workers=2,      # 多进程加载
    pin_memory=True     # 加速 GPU 传输
)

# 迭代
for batch_x, batch_y in loader:
    print(batch_x.shape)  # [32, 784]
    print(batch_y.shape)  # [32]
```

---

## 六、完整训练流程（40分钟）

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 1. 准备数据
from sklearn.datasets import load_digits
digits = load_digits()
X = torch.FloatTensor(digits.data / 16.0)  # 归一化
y = torch.LongTensor(digits.target)

dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

# 2. 定义模型
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
    
    def forward(self, x):
        return self.net(x)

model = MLP()

# 3. 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练循环
n_epochs = 20

for epoch in range(n_epochs):
    model.train()  # 训练模式
    total_loss = 0
    
    for batch_x, batch_y in train_loader:
        # 前向传播
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    
    # 5. 评估
    model.eval()  # 评估模式
    with torch.no_grad():
        outputs = model(X)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y).float().mean()
    
    print(f"Epoch {epoch+1:2d}: Loss={avg_loss:.4f}, Accuracy={accuracy:.3f}")
```

---

## 七、GPU 加速（20分钟）

```python
# 检查 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 移动模型和数据到 GPU
model = model.to(device)

# 训练时
for batch_x, batch_y in train_loader:
    batch_x = batch_x.to(device)
    batch_y = batch_y.to(device)
    
    outputs = model(batch_x)
    loss = criterion(outputs, batch_y)
    # ...

# 评估时移回 CPU
model.eval()
with torch.no_grad():
    X_gpu = X.to(device)
    outputs = model(X_gpu)
    outputs_cpu = outputs.cpu()  # 转回 CPU
```

**GPU 加速效果（估算）：**
- CPU 训练 MNIST：~100 秒/epoch
- GPU 训练 MNIST：~5 秒/epoch

---

## 八、保存与加载模型（10分钟）

```python
# 保存整个模型
torch.save(model, 'model.pth')

# 保存参数（推荐，文件更小）
torch.save(model.state_dict(), 'model_weights.pth')

# 加载
model = MLP()
model.load_state_dict(torch.load('model_weights.pth'))
model.eval()  # 评估模式

# 预测
with torch.no_grad():
    x_sample = X[0:1].to(device)
    output = model(x_sample)
    pred = output.argmax(dim=1)
    print(f"预测: {pred.item()}, 真实: {y[0].item()}")
```

---

## 九、关键函数速查

```
【创建】
torch.randn(m, n)     # 正态分布
torch.zeros(m, n)     # 零矩阵
torch.tensor([...])     # 从数据创建

【操作】
tensor.view(m, n)      # 重塑
tensor.sum()            # 求和
tensor.mean()          # 均值
tensor.argmax()         # 最大值索引

【模型】
nn.Linear(in, out)     # 全连接层
nn.ReLU()              # ReLU
nn.Conv2d(...)          # 卷积层
nn.CrossEntropyLoss()   # 交叉熵损失
nn.MSELoss()           # MSE 损失

【优化器】
optim.SGD(model.params(), lr=0.01)
optim.Adam(model.params(), lr=0.001)

【训练】
optimizer.zero_grad()   # 清零梯度
loss.backward()        # 反向传播
optimizer.step()      # 更新参数
model.train()          # 训练模式
model.eval()           # 评估模式
```

---

## 十、下一课预告

**第15课：卷积神经网络 CNN**

- 卷积操作
- 池化
- LeNet / AlexNet / ResNet

---

_整理：小爪 🐾_
