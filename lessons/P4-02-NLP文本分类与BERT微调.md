# P4-02：NLP 文本分类与 BERT 微调

> **时长**：90分钟  
> **目标**：掌握 BERT 微调做文本分类

---

## 一、BERT 文本分类（30分钟）

```python
from transformers import BertModel, BertTokenizer
import torch.nn as nn

class TextClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.fc = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output  # [CLS] 向量
        return self.fc(pooled)

model = TextClassifier(num_classes=2)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

inputs = tokenizer("I love this movie!", padding=True, truncation=True, return_tensors="pt", max_length=128)
outputs = model(**inputs)
print(f"输出: {outputs.shape}")  # [1, 2]
```

---

## 二、完整训练流程（30分钟）

```python
from transformers import AdamW
from torch.utils.data import DataLoader, TensorDataset

# 训练
optimizer = AdamW(model.parameters(), lr=2e-5)

for epoch in range(3):
    model.train()
    for batch in dataloader:
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = nn.CrossEntropyLoss()(outputs, batch['labels'])
        loss.backward()
        optimizer.step()
```

---

## 三、常用 NLP 任务（30分钟）

| 任务 | BERT 输出层 |
|------|------------|
| 文本分类 | [CLS] 向量 → FC |
| 序列标注 | 每个token向量 → FC |
| 问答任务 | start/end 向量 → FC |

---

## 四、检查清单

```
□ BERT [CLS] 向量用于分类
□ 微调：全参数 or 冻结
□ HuggingFace transformers 库使用
```

---

## 五、下一课预告

**P4-03：LangChain 快速上手**

---

_整理：小爪 🐾_
