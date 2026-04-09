# P3-09：RNN 序列建模与 LSTM 原理

> **时长**：90分钟  
> **目标**：理解序列建模和 LSTM 门控机制

---

## 一、RNN 原理（20分钟）

```python
import torch.nn as nn

rnn = nn.RNN(input_size=256, hidden_size=512, num_layers=2, batch_first=True)

# 输入：[batch, seq_len, input_size]
x = torch.randn(32, 10, 256)  # batch=32, seq=10
output, hidden = rnn(x)

print(f"输出形状: {output.shape}")   # [32, 10, 512]
print(f"隐藏状态: {hidden.shape}")    # [2, 32, 512]
```

---

## 二、LSTM 门控机制（35分钟）

```python
lstm = nn.LSTM(input_size=256, hidden_size=512, num_layers=2, batch_first=True)
output, (h_n, c_n) = lstm(x)

print(f"输出: {output.shape}")   # [32, 10, 512]
print(f"隐藏: {h_n.shape}")    # [2, 32, 512]
print(f"细胞: {c_n.shape}")    # [2, 32, 512]
```

**LSTM 三个门：**
```
遗忘门 f_t：决定丢弃什么信息  f_t = σ(W_f·[h_{t-1}, x_t])
输入门 i_t：决定添加什么新信息  i_t = σ(W_i·[h_{t-1}, x_t])
输出门 o_t：决定输出什么        o_t = σ(W_o·[h_{t-1}, x_t])
```

---

## 三、文本分类实战（35分钟）

```python
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, 2)
    
    def forward(self, x):
        embedded = self.embedding(x)  # [batch, seq_len]
        lstm_out, (h_n, _) = self.lstm(embedded)
        # 拼接双向最后隐藏状态
        hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.fc(hidden)
```

---

## 四、检查清单

```
□ RNN 处理变长序列
□ LSTM 三个门解决梯度消失
□ 双向 LSTM 效果更好
□ 文本分类用 Embedding + LSTM + FC
```

---

## 五、下一课预告

**P3-10：Seq2Seq 与注意力机制**

---

_整理：小爪 🐾_
