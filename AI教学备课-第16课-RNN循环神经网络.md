# 第16课：循环神经网络 RNN（3小时）

> 课时：3小时  
> 教学目标：掌握序列建模，理解 LSTM/GRU、Seq2Seq

---

## 一、为什么需要 RNN（20分钟）

**传统 NN / CNN 无法处理序列数据**

```
图像分类：固定大小输入 → 固定大小输出 ✓
文本分类：变长序列 → 固定类别 ✓
机器翻译：变长序列 → 变长序列 ✗
```

**RNN 的核心思想：引入"记忆"，处理变长序列**

```
普通 NN：x → hidden → output
RNN：    x → hidden → output
              ↑      ↓
              ← ← ← ←
              （循环连接）
```

---

## 二、RNN 结构详解（40分钟）

### 2.1 Elman Network（最简单 RNN）

```python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 输入到隐藏层
        self.W_xh = nn.Linear(input_size, hidden_size)
        # 隐藏层到隐藏层（循环）
        self.W_hh = nn.Linear(hidden_size, hidden_size)
        # 隐藏层到输出层
        self.W_hy = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x, h=None):
        """
        x: [batch, seq_len, input_size]  或  [seq_len, batch, input_size]
        """
        if h is None:
            h = torch.zeros(x.size(0), self.hidden_size)
        
        outputs = []
        for step in range(x.size(1)):  # 遍历序列每个时间步
            # 合并输入和上一步隐藏状态
            combined = self.W_xh(x[:, step, :]) + self.W_hh(h)
            h = self.relu(combined)
            y = self.W_hy(h)
            outputs.append(y)
        
        return torch.stack(outputs, dim=1), h  # 输出序列和最终隐藏状态
```

### 2.2 PyTorch 的 RNN 接口

```python
rnn = nn.RNN(
    input_size=10,      # 输入特征维度
    hidden_size=32,    # 隐藏状态维度
    num_layers=2,      # RNN 层数
    batch_first=True,   # batch 在第一维
    dropout=0.1        # 层间 Dropout
)

# 输入：[batch, seq_len, input_size]
x = torch.randn(8, 20, 10)  # batch=8, seq_len=20, features=10

# 输出
output, hidden = rnn(x)
print(f"输出形状: {output.shape}")   # [8, 20, 32] - 每个时间步的输出
print(f"隐藏状态形状: {hidden.shape}")  # [2, 8, 32] - 最后时刻的隐藏状态
```

---

## 三、LSTM：解决梯度消失（50分钟）

**RNN 的问题：梯度沿序列指数衰减 → 长依赖困难**

```
RNN 梯度路径：Loss → ... → ∂h_t/∂h_{t-3} → ...
              每个时间步乘以 W^T，梯度指数衰减！
```

**LSTM 引入门控机制：选择性记住/遗忘信息**

```
LSTM 单元：
  ┌─────────────────────────────────┐
  │ 遗忘门：决定丢弃什么信息          │
  │ f_t = σ(W_f · [h_{t-1}, x_t] + b_f) │
  │                                   │
  │ 输入门：决定添加什么新信息         │
  │ i_t = σ(W_i · [h_{t-1}, x_t] + b_i) │
  │ C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)│
  │                                   │
  │ 细胞状态更新：                     │
  │ C_t = f_t * C_{t-1} + i_t * C̃_t │
  │                                   │
  │ 输出门：决定输出什么               │
  │ o_t = σ(W_o · [h_{t-1}, x_t] + b_o)│
  │ h_t = o_t * tanh(C_t)            │
  └─────────────────────────────────┘
```

```python
class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 四个门的权重
        self.Wf = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wi = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wc = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wo = nn.Linear(input_size + hidden_size, hidden_size)
    
    def forward(self, x, state):
        h, c = state
        
        # 拼接输入和隐藏状态
        combined = torch.cat([x, h], dim=1)
        
        # 四个门
        f = torch.sigmoid(self.Wf(combined))  # 遗忘门
        i = torch.sigmoid(self.Wi(combined))  # 输入门
        C_tilde = torch.tanh(self.Wc(combined))  # 新候选
        o = torch.sigmoid(self.Wo(combined))  # 输出门
        
        # 更新细胞状态和隐藏状态
        c_new = f * c + i * C_tilde
        h_new = o * torch.tanh(c_new)
        
        return h_new, (h_new, c_new)
```

### PyTorch LSTM

```python
lstm = nn.LSTM(
    input_size=256,
    hidden_size=512,
    num_layers=2,
    batch_first=True,
    dropout=0.1,
    bidirectional=True  # 双向 LSTM
)

# 输入
x = torch.randn(32, 10, 256)  # [batch, seq_len, input_size]

# 输出
output, (h_n, c_n) = lstm(x)

print(f"输出形状: {output.shape}")      # [32, 10, 1024]  (bidirectional→x2)
print(f"最终隐藏: {h_n.shape}")        # [4, 32, 512]  (2层×2方向)
print(f"最终细胞: {c_n.shape}")        # [4, 32, 512]
```

---

## 四、GRU：LSTM 的简化（20分钟）

**GRU = Gated Recurrent Unit，只有两个门，比 LSTM 更简单**

```
更新门 z：控制保留多少旧信息
重置门 r：控制忽略多少旧隐藏状态

h_t = (1-z_t) * h_{t-1} + z_t * h̃_t
（类似 LSTM，但更简洁）
```

```python
gru = nn.GRU(
    input_size=256,
    hidden_size=512,
    num_layers=2,
    batch_first=True
)

output, h_n = gru(x)
print(f"输出形状: {output.shape}")  # [32, 10, 512]
```

---

## 五、文本分类实战（30分钟）

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 模拟文本数据（用整数编码）
# 假设 vocab_size=10000, max_len=200
vocab_size = 10000
max_len = 200

# 随机生成数据
X = torch.randint(0, vocab_size, (1000, max_len))
y = torch.randint(0, 2, (1000,))

# DataLoader
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 模型
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, 
                           num_layers=2, batch_first=True, 
                           bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # ×2 因为双向
    
    def forward(self, x):
        # x: [batch, seq_len]
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(embedded)
        # lstm_out: [batch, seq_len, hidden*2]
        
        # 取最后一个时间步（forward 和 backward 的最后隐藏状态拼接）
        # h_n: [num_layers*2, batch, hidden]
        forward_h = h_n[-2]    # 最后一层 forward
        backward_h = h_n[-1]   # 最后一层 backward
        hidden = torch.cat([forward_h, backward_h], dim=1)  # [batch, hidden*2]
        
        return self.fc(hidden)

model = TextClassifier(vocab_size=10000, embed_dim=128, hidden_size=256, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 训练
for epoch in range(5):
    model.train()
    total_loss = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}: Loss={total_loss/len(loader):.4f}")
```

---

## 六、Seq2Seq：机器翻译（30分钟）

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True)
    
    def forward(self, x):
        embedded = self.embedding(x)  # [batch, src_len, embed]
        outputs, (hidden, cell) = self.lstm(embedded)
        return hidden, cell  # 只传递最终隐藏状态


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden, cell):
        embedded = self.embedding(x)  # [batch, tgt_len, embed]
        outputs, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        outputs = self.fc(outputs)  # [batch, tgt_len, vocab_size]
        return outputs, hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_dim, hidden_size):
        super().__init__()
        self.encoder = Encoder(src_vocab, embed_dim, hidden_size)
        self.decoder = Decoder(tgt_vocab, embed_dim, hidden_size)
    
    def forward(self, src, tgt):
        # 编码
        hidden, cell = self.encoder(src)
        
        # 解码
        outputs = self.decoder(tgt, hidden, cell)
        return outputs

# 训练
model = Seq2Seq(src_vocab=10000, tgt_vocab=10000, embed_dim=256, hidden_size=512)
optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    for src, tgt in dataloader:
        # src: [batch, src_len], tgt: [batch, tgt_len]
        
        optimizer.zero_grad()
        
        # Teacher Forcing：解码时使用真实标签作为下一步输入
        decoder_outputs = model(src, tgt[:, :-1])  # [batch, tgt_len-1, vocab]
        
        # 计算损失
        loss = criterion(
            decoder_outputs.reshape(-1, 10000),  # [batch*tgt_len, vocab]
            tgt[:, 1:].reshape(-1)                 # [batch*tgt_len]
        )
        
        loss.backward()
        optimizer.step()
```

---

## 七、关键公式速记卡

```
【RNN 前向】
h_t = tanh(W_xh · x_t + W_hh · h_{t-1} + b)

【LSTM】
遗忘门: f_t = σ(W_f · [h_{t-1}, x_t])
输入门: i_t = σ(W_i · [h_{t-1}, x_t])
新候选: C̃_t = tanh(W_C · [h_{t-1}, x_t])
细胞更新: C_t = f_t * C_{t-1} + i_t * C̃_t
输出门: o_t = σ(W_o · [h_{t-1}, x_t])
隐藏状态: h_t = o_t * tanh(C_t)

【GRU】
更新门: z_t = σ(W_z · [h_{t-1}, x_t])
重置门: r_t = σ(W_r · [h_{t-1}, x_t])
新隐藏: h̃_t = tanh(W · [r_t * h_{t-1}, x_t])
最终: h_t = (1-z_t) * h_{t-1} + z_t * h̃_t
```

---

## 八、下一课预告

**第17课：Transformer 与注意力机制**

- Self-Attention
- Multi-Head Attention
- Transformer 架构
- BERT / GPT 核心原理

---

_整理：小爪 🐾_
