# P3-10：Seq2Seq 与注意力机制 + Attention Is All You Need 解读

> **时长**：90分钟  
> **目标**：理解 Seq2Seq 架构、注意力机制，以及 Transformer 原始论文

---

## 一、Seq2Seq 结构（15分钟）

```python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True)
    
    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, cell) = self.lstm(embedded)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden, cell):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded, (hidden, cell))
        return self.fc(lstm_out)
```

**Seq2Seq 问题：**
```
- 信息瓶颈：最后一个 hidden state 需要承载全部信息
- 梯度消失：长序列难以传递信息
- 位置不敏感：RNN 本质上是顺序处理
```

---

## 二、注意力机制（25分钟）

```python
def attention(query, key, value):
    """
    Scaled Dot-Product Attention
    
    Q: query (目标查询)
    K: key (被查询的键)
    V: value (实际内容)
    
    公式: Attention(Q,K,V) = softmax(QK^T / √d_k) V
    """
    d_k = key.size(-1)
    
    # 1. 计算 Q 和 K 的点积
    scores = torch.matmul(query, key.transpose(-2, -1))
    
    # 2. 缩放
    scores = scores / (d_k ** 0.5)
    
    # 3. Softmax 获取注意力权重
    attn_weights = torch.softmax(scores, dim=-1)
    
    # 4. 加权求和
    output = torch.matmul(attn_weights, value)
    
    return output, attn_weights

# Self-Attention：Q、K、V 都来自同一个序列
Q = K = V = torch.randn(32, 10, 256)  # [batch, seq, d_model]
output, attn = attention(Q, K, V)
print(f"注意力输出: {output.shape}")  # [32, 10, 256]
print(f"注意力权重: {attn.shape}")  # [32, 10, 10]
```

**Key-Value-Query 直观：**
```
Query：你当前需要查询的信息（Decoder 当前状态）
Key：每个位置的索引标签（Encoder 各位置）
Value：每个位置的实际内容（Encoder 各位置）

Attention = 用 Query 在所有 Key 中找相关项，然后取出对应的 Value

例子：翻译 "I love you" → "我 爱 你"
- 解码"爱"时，Query 是"爱"的状态
- Key 是"I", "love", "you"的位置编码
- Attention 权重会显示"love"最重要
```

---

## 三、Key-Value-Query 深入理解（10分钟）

```python
# Multi-Head Attention 中的 Q/K/V 投影
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 线性投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, query, key, value, mask=None):
        batch = query.size(0)
        
        # 投影 + 分头
        Q = self.W_q(query).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)
        
        # 合并多头 + 输出投影
        output = output.transpose(1, 2).contiguous().view(batch, -1, self.num_heads * self.d_k)
        return self.W_o(output)

# 测试
mha = MultiHeadAttention(d_model=256, num_heads=8)
x = torch.randn(32, 10, 256)
output = mha(x, x, x)
print(f"Multi-Head 输出: {output.shape}")  # [32, 10, 256]
```

---

## 四、Attention Is All You Need 论文解读（30分钟）

> **论文**：Vaswani et al., "Attention Is All You Need", NeurIPS 2017

### 4.1 论文核心贡献

```
1. 完全基于注意力机制，摒弃 RNN
2. 提出 Multi-Head Attention
3. 提出 Positional Encoding
4. 训练更快，更容易并行
```

### 4.2 论文结构图

```
                    ┌─────────────────────────────────────┐
                    │            Encoder                   │
                    │  ┌─────────────────────────────┐     │
Input → Embedding   │  │ Multi-Head Self-Attention  │     │
        + PosEnc    │  │ + Add & LayerNorm           │     │
        ↓           │  └─────────────────────────────┘     │
        ↓           │  ┌─────────────────────────────┐     │
                    │  │ Feed-Forward                │     │
                    │  │ + Add & LayerNorm           │     │
                    │  └─────────────────────────────┘     │
                    └─────────────────────────────────────┘
                              ↓ N×
                              ↓
                    ┌─────────────────────────────────────┐
                    │            Decoder                   │
                    │  ┌─────────────────────────────┐     │
Output → Embedding  │  │ Masked Self-Attention        │     │
        + PosEnc    │  │ + Add & LayerNorm            │     │
        ↓           │  └─────────────────────────────┘     │
        ↓           │  ┌─────────────────────────────┐     │
                    │  │ Cross-Attention (to Encoder) │     │
                    │  │ + Add & LayerNorm            │     │
                    │  └─────────────────────────────┘     │
                    │  ┌─────────────────────────────┐     │
                    │  │ Feed-Forward                 │     │
                    │  │ + Add & LayerNorm            │     │
                    │  └─────────────────────────────┘     │
                    └─────────────────────────────────────┘
                              ↓
                         Linear + Softmax → Output
```

### 4.3 论文关键公式

```python
# 1. Scaled Dot-Product Attention
"""
Attention(Q, K, V) = softmax(QK^T / √d_k) V

除以 √d_k 的原因：
- d_k 越大，点积越大，softmax 后梯度越小
- 缩放防止进入 softmax 的饱和区
"""

# 2. Multi-Head Attention
"""
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

论文设置：h=8, d_k=d_v=d_model/h=64
"""

# 3. Positional Encoding
"""
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

选择 sin/cos 的原因：
- 每个位置有唯一的编码
- 相对位置可以通过线性变换表示
- 无需学习，泛化能力强
"""
```

### 4.4 论文训练设置

```python
# 论文中的超参数（原始 Transformer）
config = {
    'd_model': 512,        # 嵌入维度
    'num_heads': 8,        # 注意力头数
    'num_layers': 6,       # Encoder/Decoder 层数
    'd_ff': 2048,          # Feed-Forward 隐藏层维度
    'dropout': 0.1,        # Dropout 比例
    'max_len': 5000,       # 最大序列长度
}

# 训练技巧
# - Label Smoothing (0.1)
# - Adam (β1=0.9, β2=0.98, ε=10^-9)
# - Warmup: 前 4000 步学习率线性增长，后线性下降
lr = lambda step: d_model ** -0.5 * min(step ** -0.5, step * 4000 ** -1.5)
```

### 4.5 论文核心结论

```
1. 注意力机制可以替代 RNN
2. Self-Attention 计算复杂度 O(n²·d)，适合短序列
3. Multi-Head 让模型关注不同子空间的信息
4. Positional Encoding 是必要的（否则是 permutation invariant）
5. 机器翻译效果大幅超越之前的 RNN seq2seq + Attention
```

---

## 五、Decoder Masked Attention（10分钟）

```python
def create_causal_mask(size):
    """
    创建下三角 mask，防止看到未来位置
    用于 Decoder 的 Self-Attention
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
    return mask

def create_padding_mask(seq):
    """
    创建 padding mask，忽略 padding tokens
    """
    return (seq == 0).unsqueeze(1).unsqueeze(2)

# 测试
seq = torch.tensor([[1, 2, 3, 0, 0]])  # padding at end
print(f"Padding mask:\n{create_padding_mask(seq)}")

size = 4
print(f"Causal mask:\n{create_causal_mask(size)}")
```

---

## 六、检查清单

```
□ Seq2Seq = Encoder（压缩）+ Decoder（生成）
□ Attention = Q/K/V 三元素
□ Attention(Q,K,V) = softmax(QK^T/√d)V
□ Self-Attention：Q、K、V 来自同一序列
□ Masked Attention：防止看到未来 token
□ Cross-Attention：Query 来自 Decoder，K/V 来自 Encoder
□ Multi-Head：并行多个 Attention，捕捉不同子空间
□ Positional Encoding：注入序列顺序信息
□ Paper: "Attention Is All You Need" (Vaswani et al., 2017)
```

---

## 七、下一课预告

**P3-11：Transformer 架构详解**

---

_整理：小爪 🐾_
