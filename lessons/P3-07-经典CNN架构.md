# P3-07：经典 CNN 架构

> **时长**：60分钟  
> **目标**：理解 LeNet / AlexNet / VGG 演进

---

## 一、LeNet-5（1998）（15分钟）

```python
# 第一个成功的 CNN，用于手写数字识别
lenet = nn.Sequential(
    nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),  # 32→16
    nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2),           # 16→8
    nn.Flatten(),
    nn.Linear(16*5*5, 120), nn.ReLU(),
    nn.Linear(120, 84), nn.ReLU(),
    nn.Linear(84, 10)
)
```

---

## 二、AlexNet（2012 ImageNet 冠军）（15分钟）

```python
# 关键创新：ReLU、Dropout、GPU训练、数据增强
alexnet = nn.Sequential(
    nn.Conv2d(3, 96, 11, stride=4, padding=2), nn.ReLU(), nn.MaxPool2d(3, stride=2),
    nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, stride=2),
    nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
    nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(),
    nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(3, stride=2),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(256, 10)
)
```

---

## 三、VGG（2014）（15分钟）

```python
# 核心：用多个 3×3 小卷积代替大卷积
vgg_block = nn.Sequential(
    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2, stride=2)
)
# 3个3×3 ≈ 1个7×7，但参数更少，非线性更多
```

---

## 四、架构对比（15分钟）

| 网络 | 年份 | Top-5 错误率 | 参数量 |
|------|------|-------------|--------|
| LeNet | 1998 | — | 60K |
| AlexNet | 2012 | 15.3% | 60M |
| VGG-16 | 2014 | 7.4% | 138M |

---

## 五、检查清单

```
□ LeNet：5层， MNIST
□ AlexNet：ReLU + Dropout + GPU训练
□ VGG：多个小卷积核代替大核
□ 趋势：网络越来越深，越来越复杂
```

---

## 六、下一课预告

**P3-08：ResNet 残差连接与迁移学习**

---

_整理：小爪 🐾_
