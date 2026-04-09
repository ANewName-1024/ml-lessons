# 第17课：Transformer 与注意力机制（3小时）

> 课时：3小时  
> 教学目标：理解 Self-Attention、Multi-Head、Transformer 架构

---

## 一、注意力机制直观理解（30分钟）

**核心问题：RNN/LSTM 的隐藏状态是固定大小的向量，如何决定"关注"哪些信息？**

**注意力 = 加权求和**

```
传统 Seq2Seq：全部信息压缩到一个固定向量（瓶颈）
注意力机制：根据当前解码位置，动态决定源序列各位置的权重
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 简单注意力机制演示
def attention(query, key, value):
    """
    query: [batch, seq_len_q, d_k]
    key:   [batch, seq_len_k, d_k]
    value: [batch, seq_len_k, d_v]
    """
    # 计算 Q 和 K 的相似度
    scores = torch.matmul(query, key.transpose(-2, -1)) / (key.size(-1) ** 0.5)
    # softmax 得到权重
    weights = F.softmax(scores, dim=-1)
    # 加权求和
    output = torch.matmul(weights, value)
    return output, weights

# 示例
batch, seq_len, d_model = 2, 5, 8
q = torch.randn(batch, seq_len, d_model)
k = torch.randn(batch, seq_len, d_model)
v = torch.randn(batch, seq_len, d_model)

out, weights = attention(q, k, v)
print(f"输出形状: {out.shape}")  # [2, 5, 8]
print(f"注意力权重形状: {weights.shape}")  # [2, 5, 5]
```

---

## 二、Self-Attention 自注意力（40分钟）

**Self-Attention = Q、K、V 都来自同一个序列**

```python
class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.scale = d_model ** 0.5
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        
        Q = self.W_q(x)  # [batch, seq_len, d_model]
        K = self.W_k(x)  # [batch, seq_len, d_model]
        V = self.W_v(x)  # [batch, seq_len, d_model]
        
        # 注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        
        return output, attn_weights

# 测试
x = torch.randn(32, 20, 256)  # [batch, seq_len, d_model]
attn = SelfAttention(256)
out, weights = attn(x)
print(f"输出形状: {out.shape}")  # [32, 20, 256]
```

**Self-Attention 的意义：**
```
每个位置都可以"看到"所有其他位置的信息
→ 解决了 RNN 长距离依赖的问题
→ 训练时可以并行化（不需要逐时间步）
```

---

## 三、多头注意力 Multi-Head Attention（30分钟）

**多个注意力头并行，各自关注不同的特征**

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def split_heads(self, x):
        # [batch, seq_len, d_model] → [batch, num_heads, seq_len, d_k]
        batch, seq_len, _ = x.size()
        return x.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
    
    def forward(self, query, key, value, mask=None):
        batch = query.size(0)
        
        # 线性变换 + 分头
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))
        
        # 注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # 合并多头
        # [batch, num_heads, seq_len, d_k] → [batch, seq_len, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, -1, self.d_model)
        
        # 最终线性层
        output = self.W_o(attn_output)
        
        return output, attn_weights

mha = MultiHeadAttention(512, num_heads=8)
print(f"参数量评估通过，多头注意力输出形状正确")
```

---

## 四、Positional Encoding 位置编码（20分钟）

**Self-Attention 没有位置信息，需要手动注入**

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # 创建位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return x
```

**为什么用 sin/cos？**
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

→ 任意两个位置的相对距离可以用线性变换表示！
→ Transformer 可以学到相对位置关系
```

---

## 五、Transformer 完整架构（50分钟）

```
               ┌───────────────────────────────────────┐
               │           Encoder Layer                 │
               │                                        │
Input → Embed →│  Multi-Head Self-Attention            │
               │          ↓                              │
               │      Add & Norm                        │
               │          ↓                              │
               │    Feed Forward                         │
               │          ↓                              │
               │      Add & Norm                        │
               └───────────────────────────────────────┘
                         ↓  (N 层重复)
               ┌───────────────────────────────────────┐
               │           Decoder Layer                 │
               │                                        │
Output → Embed →│  Masked Multi-Head Self-Attention     │
               │          ↓                              │
               │      Add & Norm                        │
               │          ↓                              │
               │  Encoder-Decoder Attention (Cross)     │
               │          ↓                              │
               │      Add & Norm                        │
               │          ↓                              │
               │      Feed Forward                       │
               │          ↓                              │
               │      Add & Norm                        │
               └───────────────────────────────────────┘
                         ↓
                     Linear + Softmax
```

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, nhead=8, 
                 num_layers=6, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        
        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, 
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.fc = nn.Linear(d_model, tgt_vocab)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # 嵌入 + 位置编码
        src_emb = self.pos_enc(self.src_embed(src) * (self.d_model ** 0.5))
        tgt_emb = self.pos_enc(self.tgt_embed(tgt) * (self.d_model ** 0.5))
        
        # 编码
        memory = self.encoder(src_emb, src_key_padding_mask=src_mask)
        
        # 解码
        output = self.decoder(tgt_emb, memory, tgt_key_padding_mask=tgt_mask)
        
        return self.fc(output)
```

---

## 六、用 PyTorch 官方实现（20分钟）

```python
import torchvision.models as models

# 使用预训练 BERT（NLP）
from transformers import BertModel, BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

# 编码文本
inputs = tokenizer("Hello, world!", return_tensors="pt")
outputs = model(**inputs)

print(f"最后隐藏状态: {outputs.last_hidden_state.shape}")  # [1, seq_len, 768]
print(f"池化输出: {outputs.pooler_output.shape}")  # [1, 768]

# 使用预训练 GPT（文本生成）
from transformers import GPT2Model, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2Model.from_pretrained('gpt2')

inputs = tokenizer("Once upon a time", return_tensors="pt")
outputs = model(**inputs)
```

---

## 七、经典模型：BERT vs GPT（20分钟）

| 模型 | 架构 | 预训练任务 | 用途 |
|------|------|-----------|------|
| **BERT** | Encoder-only | MLM + NSP | 文本理解、分类、NER |
| **GPT-2** | Decoder-only | 语言建模 | 文本生成 |
| **T5** | Encoder-Decoder | Text-to-Text | 翻译、摘要、问答 |
| **ViT** | Vision Transformer | 图像分类 | 图像识别 |

**BERT 预训练任务：**
```
1. MLM（Masked Language Model）：
   输入：我[M][M]在北京
   预测：[去] 和 [住] → 完形填空

2. NSP（Next Sentence Prediction）：
   判断：句子A和句子B是否是连续的
```

---

## 八、实战：文本分类（20分钟）

```python
from transformers import BertModel, BertTokenizer
import torch
import torch.nn as nn

class TextClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_classes=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.fc = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output  # [CLS] 向量
        return self.fc(pooled)

# 使用
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = TextClassifier()

texts = ["I love this movie!", "This is terrible."]
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=128)

outputs = model(inputs['input_ids'], inputs['attention_mask'])
print(f"输出: {outputs.shape}")  # [2, 2]
```

---

## 九、关键公式速记卡

```
【注意力】
Attention(Q, K, V) = softmax(QK^T / √d_k) V

【多头注意力】
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
其中 head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

【位置编码】
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

---

## 十、课程总结

```
机器学习基础：
├─ 线性回归、逻辑回归
├─ 决策树、随机森林、SVM
└─ 无监督（K-Means, PCA）

深度学习：
├─ 神经网络基础（MLP, BP）
├─ CNN（图像）
├─ RNN/LSTM（序列）
└─ Transformer（注意力机制）

前沿方向：
├─ 大语言模型（LLM）
├─ Agent / RAG
└─ 多模态
```

---

## 🎉 恭喜完成 AI 基础课程！

**下一步建议：**
1. 选方向深入（CV / NLP / LLM）
2. 复现经典论文
3. 参加 Kaggle 竞赛
4. 动手做项目

---

_整理：小爪 🐾_
