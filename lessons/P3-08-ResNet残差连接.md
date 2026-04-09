# P3-08：ResNet 残差连接与迁移学习

> **时长**：60分钟  
> **目标**：理解残差连接和迁移学习

---

## 一、深度网络的退化问题（10分钟）

```
网络越深，训练误差反而更高
原因：深层网络更难优化

解决方案：残差连接（Skip Connection）
```

---

## 二、残差块（20分钟）

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # 残差连接！
        return torch.relu(out)
```

---

## 三、迁移学习（30分钟）

```python
import torchvision.models as models

# 方式1：直接用预训练模型
model = models.resnet18(pretrained=True)

# 方式2：修改最后一层
model.fc = nn.Linear(model.fc.in_features, 10)

# 冻结前面层
for param in model.parameters():
    param.requires_grad = False
model.fc.weight.requires_grad = True
model.fc.bias.requires_grad = True

# 常用预训练模型
models.resnet18(pretrained=True)   # 快但不准
models.resnet50(pretrained=True)   # 准但慢
models.efficientnet_b0(pretrained=True)  # 平衡
```

---

## 四、检查清单

```
□ 残差连接：output = F(x) + x
□ 解决深层网络优化困难
□ 迁移学习：复用预训练权重
□ 冻结/微调策略
```

---

## 五、下一课预告

**P3-09：RNN 序列建模与 LSTM 原理**

---

_整理：小爪 🐾_
