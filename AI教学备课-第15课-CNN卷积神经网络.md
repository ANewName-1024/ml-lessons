# 第15课：卷积神经网络 CNN（3小时）

> 课时：3小时  
> 教学目标：掌握卷积、池化、经典 CNN 架构、迁移学习

---

## 一、为什么需要 CNN（15分钟）

**全连接层的问题：**
```
输入 224×224×3 = 150,528 个参数
第一层 1000 个神经元 → 150,528,000 个参数！！

问题：
1. 参数量巨大，训练慢
2. 容易过拟合
3. 丢失空间结构信息
```

**图像的特点：**
- 相邻像素相关性高（空间局部性）
- 图像不同位置有相似的模式（平移不变性）

**CNN 的优势：**
- 局部感受野：只关注局部特征
- 权重共享：大大减少参数量
- 空间层次：逐层提取从边缘到语义的特征

---

## 二、卷积操作详解（50分钟）

### 2.1 单通道卷积

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 定义卷积核（边缘检测）
kernel = torch.tensor([
    [[-1, -1, -1],
     [ 0,  0,  0],
     [ 1,  1,  1]]
], dtype=torch.float32).unsqueeze(0)  # [1, 1, 3, 3]

# 输入图像（简化）
image = torch.tensor([
    [[ 0,  0,  0,  0,  0],
     [ 0,  1,  1,  1,  0],
     [ 0,  1,  1,  1,  0],
     [ 0,  1,  1,  1,  0],
     [ 0,  0,  0,  0,  0]]
], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, 5, 5]

# 卷积层
conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, bias=False)
conv.weight.data = kernel

# 前向传播
output = conv(image)
print(f"输出形状: {output.shape}")  # [1, 1, 3, 3]
print(output)
```

### 2.2 卷积的几个关键参数

```python
# stride（步长）：卷积核移动的步长
conv_stride2 = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=0, bias=False)

# padding（填充）：在输入周围补0
conv_pad1 = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)  # 输出大小不变

# 计算输出大小公式：
# Output_size = floor((Input_size + 2*Padding - Kernel_size) / Stride + 1)
```

### 2.3 多通道卷积

```python
# 输入：[batch, in_channels, H, W]
# 输出：[batch, out_channels, H', W']

# in_channels=3（RGB），out_channels=16，kernel_size=3
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)

x = torch.randn(8, 3, 224, 224)  # batch=8, 3通道, 224x224
y = conv(x)
print(y.shape)  # [8, 16, 224, 224]  # 16个特征图
```

**权重形状：**
```python
print(conv.weight.shape)  # [16, 3, 3, 3]
# 16个卷积核，每个3通道，每个核3x3
# 参数量 = 16 × 3 × 3 × 3 = 432（远少于全连接的 150528！）
```

---

## 三、池化层（20分钟）

**作用：降维、减少计算量、增加感受野**

```python
# 最大池化（最常用）
pool = nn.MaxPool2d(kernel_size=2, stride=2)

# 平均池化
avg_pool = nn.AveragePool2d(kernel_size=2, stride=2)

x = torch.randn(1, 1, 4, 4)
print(nn.MaxPool2d(2)(x).shape)  # [1, 1, 2, 2]

# 全局平均池化（常用在网络最后）
global_pool = nn.AdaptiveAvgPool2d(1)  # 输出 [batch, channels, 1, 1]
```

---

## 四、完整 CNN 架构（40分钟）

```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Conv Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 32x32 -> 16x16
        )
        # Conv Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 16x16 -> 8x8
        )
        # 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=10)
print(model)
```

---

## 五、经典 CNN 架构（30分钟）

### 5.1 LeNet-5（1998）

```
Input(32x32) 
  → Conv(6, 5x5) → AvgPool(2)
  → Conv(16, 5x5) → AvgPool(2)
  → FC(120) → FC(84) → FC(10)
```

### 5.2 AlexNet（2012）- 深度学习元年

```
Input(224x224x3)
  → Conv(96, 11x11, stride=4) → MaxPool(3, stride=2)
  → Conv(256, 5x5) → MaxPool(3, stride=2)
  → Conv(384, 3x3) × 2
  → Conv(256, 3x3) → MaxPool(3, stride=2)
  → FC(4096) → FC(4096) → FC(1000)
```

### 5.3 VGG（2014）

```
核心思想：用小卷积核(3x3)堆叠代替大卷积核

3个3x3 ≈ 1个7x7，但参数量更少，非线性更多
```

### 5.4 ResNet（2015）- 残差连接

```
关键创新：跳跃连接（Skip Connection）

普通：x → Conv → Conv → output
ResNet：x → Conv → Conv → + → output
                    ↑
                   x（跳跃连接）

作用：让梯度直接回传，解决深层网络训练困难
```

```python
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 跳跃连接（维度不匹配时需要投影）
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # 残差连接！
        return torch.relu(out)
```

---

## 六、迁移学习（30分钟）

**使用预训练模型，省时省力！**

```python
import torchvision.models as models

# 方式1：加载预训练模型
model = models.resnet18(pretrained=True)

# 方式2：只加载结构，用随机权重
model = models.resnet18(pretrained=False)

# 修改最后一层（适应自己的分类任务）
model.fc = nn.Linear(model.fc.in_features, 10)

# 冻结前面的层（只训练最后一层）
for param in model.parameters():
    param.requires_grad = False
model.fc.weight.requires_grad = True
model.fc.bias.requires_grad = True

# 训练
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
```

** torchvision 常用预训练模型：**

| 模型 | Top-1 错误率 | 参数量 |
|------|-------------|--------|
| ResNet18 | 30.43% | 11.7M |
| ResNet50 | 24.01% | 25.6M |
| VGG16 | 28.41% | 138M |
| EfficientNet-B0 | 25.85% | 5.3M |

---

## 七、CIFAR-10 实战（30分钟）

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 数据增强
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 加载数据
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
testloader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)

# 使用 ResNet18（迁移学习）
model = torchvision.models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 10)

model = model.cuda()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# 训练
for epoch in range(10):
    model.train()
    total_loss = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.cuda(), targets.cuda()
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    scheduler.step()
    
    # 测试
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    print(f"Epoch {epoch+1}: Loss={total_loss/len(trainloader):.4f}, Acc={100.*correct/total:.2f}%")
```

---

## 八、关键公式速查

```
【卷积输出大小】
H_out = floor((H_in + 2*Padding - Kernel_size) / Stride + 1)

【参数量】
Conv: K_h × K_w × C_in × C_out + C_out
  （不含 bias：K_h × K_w × C_in × C_out）

【ResNet 残差】
output = F(x) + x
```

---

## 九、下一课预告

**第16课：循环神经网络 RNN**

- 序列数据处理
- LSTM / GRU
- Seq2Seq

---

_整理：小爪 🐾_
