# P3-12：BERT/GPT 原理与使用

> **时长**：60分钟  
> **目标**：理解预训练语言模型

---

## 一、BERT：双向 Encoder（20分钟）

**预训练任务：**
```
1. MLM（Masked Language Model）：
   输入：我[M]在北京  → 预测：[去]

2. NSP（Next Sentence Prediction）：
   判断：句子A和B是否连续
```

```python
from transformers import BertModel, BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

inputs = tokenizer("Hello, world!", return_tensors="pt")
outputs = model(**inputs)
print(f"最后隐藏: {outputs.last_hidden_state.shape}")  # [1, seq, 768]
```

---

## 二、GPT：单向 Decoder（20分钟）

**预训练任务：**
```
语言建模：给定前文，预测下一个词

GPT = Transformer Decoder
BERT = Transformer Encoder
```

```python
from transformers import GPT2Model, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2Model.from_pretrained('gpt2')

inputs = tokenizer("Once upon a time", return_tensors="pt")
outputs = model(**inputs)
```

---

## 三、对比总结（10分钟）

| 模型 | 架构 | 预训练 | 擅长任务 |
|------|------|--------|----------|
| BERT | Encoder | MLM+NSP | 理解：分类、NER、问答 |
| GPT-2 | Decoder | LM | 生成：续写、翻译 |
| T5 | Encoder-Decoder | Text2Text | 各种任务统一框架 |

---

## 四、应用实战（10分钟）

```python
# 文本分类（BERT微调）
from transformers import BertForSequenceClassification

model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
outputs = model(**inputs)
logits = outputs.logits
pred = logits.argmax(dim=1)
```

---

## 五、检查清单

```
□ BERT = 双向 Encoder，MLM 预训练
□ GPT = 单向 Decoder，LM 预训练
□ T5 = Encoder-Decoder，统一框架
□ HuggingFace transformers 库调用
```

---

## 🎉 Phase 3 深度学习完成！

---

## 六、下一课预告

**P4-01：CV 目标检测 YOLO 实战**

---

_整理：小爪 🐾_
