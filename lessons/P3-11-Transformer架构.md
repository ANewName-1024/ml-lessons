# P3-11：Transformer 架构详解

> **时长**：90分钟  
> **目标**：理解完整 Transformer 架构

---

## 一、整体架构（15分钟）

```
输入 → Embedding + 位置编码
        ↓
     Encoder Layer（N×）
        ↓
     Decoder Layer（N×）
        ↓
     Linear + Softmax → 输出
```

---

## 二、位置编码（15分钟）

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
```

---

## 三、Multi-Head Attention（30分钟）

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V, mask=None):
        batch = Q.size(0)
        
        Q = self.W_q(Q).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)
        
        output = output.transpose(1, 2).contiguous().view(batch, -1, self.num_heads * self.d_k)
        return self.W_o(output)
```

---

## 四、PyTorch 官方实现（30分钟）

```python
import torchvision.models as models
from transformers import BertModel, BertTokenizer

# 使用 BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

inputs = tokenizer("Hello world!", return_tensors="pt")
outputs = model(**inputs)
print(f"最后隐藏状态: {outputs.last_hidden_state.shape}")  # [1, seq, 768]
```

---

## 五、检查清单

```
□ Transformer = 自注意力 + 前馈网络
□ 位置编码注入序列顺序
□ 多头注意力：并行多个注意力头
□ BERT 用 Encoder，GPT 用 Decoder
```

---

## 六、下一课预告

**P3-12：BERT/GPT 原理与使用**

---

_整理：小爪 🐾_
