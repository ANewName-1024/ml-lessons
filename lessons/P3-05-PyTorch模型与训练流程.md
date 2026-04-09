# P3-05：PyTorch 模型与训练流程

> **时长**：90分钟  
> **目标**：掌握 nn.Module 和完整训练流程

---

## 一、定义模型（20分钟）

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
    
    def forward(self, x):
        return self.net(x)

model = MLP()
print(model)
```

---

## 二、DataLoader（15分钟）

```python
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for batch_x, batch_y in loader:
    print(batch_x.shape)  # [32, 784]
    break
```

---

## 三、完整训练循环（30分钟）

```python
import torch.optim as optim

model = MLP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

n_epochs = 20
for epoch in range(n_epochs):
    model.train()
    for batch_x, batch_y in loader:
        optimizer.zero_grad()   # 清零梯度
        outputs = model(batch_x)  # 前向传播
        loss = criterion(outputs, batch_y)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted = torch.max(outputs, 1)
        acc = (predicted == y_test).float().mean()
    print(f"Epoch {epoch+1}: Loss={loss.item():.4f}, Acc={acc:.3f}")
```

---

## 四、检查清单

```
□ nn.Sequential 定义模型
□ DataLoader 批量加载
□ zero_grad → forward → backward → step
□ model.train() / model.eval() 切换模式
□ torch.no_grad() 评估时不计算梯度
```

---

## 五、下一课预告

**P3-06：卷积操作与图像滤波**

---

_整理：小爪 🐾_
