# P4-10：LoRA / QLoRA 微调方法

> **时长**：90分钟  
> **目标**：掌握轻量级微调技术，在有限资源下微调大模型

---

## 一、为什么需要 LoRA？（15分钟）

```
全参数微调的问题：
- 7B 模型全参数微调需要 28GB+ 显存
- 70B 模型需要 280GB+ 显存
- 每个下游任务都需要保存一份完整模型

LoRA 的核心思想：
不训练全部参数，只训练低秩分解后的增量参数
```

**LoRA 原理：**
```
原始权重: W₀ ∈ R^(d×k)
增量更新: ΔW = B·A, 其中 B∈R^(d×r), A∈R^(r×k), r << min(d,k)

前向: h = W₀x + ΔWx = W₀x + BAX

训练参数: d×r + r×k ≈ 2×d×r (远小于 d×k)
例如: d=4096, k=4096, r=8 → 训练 65536 参数 vs 16777216 参数
```

---

## 二、LoRA 代码实现（25分钟）

```python
import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    """LoRA 实现的线性层"""
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        
        # 原权重冻结
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.weight.requires_grad = False
        self.bias.requires_grad = False
        
        # LoRA 增量参数
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
    def forward(self, x):
        # 原权重输出 + LoRA 输出
        h_base = torch.nn.functional.linear(x, self.weight, self.bias)
        h_lora = x @ self.lora_A.T @ self.lora_B.T
        return h_base + (self.alpha / self.rank) * h_lora

# 测试
layer = LoRALinear(512, 512, rank=8, alpha=16)
x = torch.randn(32, 512)
output = layer(x)
print(f"输出形状: {output.shape}")
print(f"可训练参数: {sum(p.numel() for p in layer.parameters() if p.requires_grad)}")
```

---

## 三、PyTorch 微调实战（20分钟）

```python
from peft import get_peft_model, LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

# LoRA 配置
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                    # 秩，越大越强但参数量越多
    lora_alpha=16,          # 缩放因子
    lora_dropout=0.05,      # Dropout
    target_modules=[        # 应用 LoRA 的模块
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    bias="none",
)

# 应用 LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 打印: "trainable params: 8,388,608 || all params: 6,738,415,616 || 0.124%"
```

**训练：**
```python
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./lora_model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    fp16=True,
    logging_steps=10,
    save_steps=500,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
)

trainer.train()

# 保存 LoRA 权重（只保存增量）
model.save_pretrained("./lora_weights")
```

---

## 四、QLoRA：量化 + LoRA（20分钟）

```
QLoRA = 4-bit NormalFloat 量化 + LoRA + 分页优化器

核心思想：
- 用 4-bit 量化原模型权重（大幅降低显存）
- LoRA 只在少量参数上训练
- 训练时反量化到 16-bit，但梯度回传只在 LoRA 参数上
```

```python
# pip install bitsandbytes

from transformers import BitsAndBytesConfig

# 4-bit 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,     # 双重量化
)

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

# 应用 LoRA
model = get_peft_model(model, lora_config)

# 分页优化器（处理梯度检查点溢出）
from peft import PageOptimizer
```

**显存对比：**
| 方法 | 7B 模型 | 70B 模型 |
|------|---------|----------|
| 全参数微调 | ~28GB | ~280GB |
| LoRA | ~14GB | ~140GB |
| QLoRA | ~6GB | ~60GB |

---

## 五、LoRA 权重合并与推理（10分钟）

```python
from peft import PeftModel

# 方式1：合并到原模型
base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, "./lora_weights")
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")

# 方式2：直接加载 LoRA 推理
base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, "./lora_weights")

# 推理
input_ids = tokenizer("Hello, how are you?", return_tensors="pt").input_ids.to("cuda")
outputs = model.generate(input_ids, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

---

## 六、多个 LoRA 组合（5分钟）

```python
# 组合多个 LoRA
from peft import PeftModel

model = AutoModelForCausalLM.from_pretrained(model_name)

# 添加多个 LoRA（不同权重）
model.add_adapter("style_lora", adapter_name="style")
model.add_adapter("character_lora", adapter_name="character")

# 激活特定 adapter
model.set_adapter("style")
output = model.generate(...)

# 混合使用
model.enable_fusion_attention()
```

---

## 七、LoRA 超参数选择指南

| 参数 | 建议值 | 说明 |
|------|--------|------|
| r (秩) | 4-64 | 越大越强，但也可能过拟合 |
| alpha | 2×r | 缩放因子 |
| dropout | 0.0-0.1 | 防止过拟合 |
| target_modules | 根据模型 | 通常是 Q/V/K/O 投影 |

```
经验法则：
- 简单任务（小数据集）：r=4 或 r=8
- 复杂任务（大数据集）：r=16 或 r=32
- 记忆任务（角色扮演）：r=64 或更高
```

---

## 八、QLoRA 实战：微调 Llama 2（15分钟）

```python
# 完整 QLoRA 训练脚本
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32))

training_args = TrainingArguments(
    output_dir="./llama2-qlora",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optimization="paged_adamw_32bit",  # 分页优化器
    fp16=True,
    save_steps=100,
)

trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
trainer.train()
```

---

## 九、Kaggle 练习指引

**推荐资源：**
- [Fine-tuning Llama 2 with QLoRA](https://www.kaggle.com/code/mlabonne/fine-tune-llama-2-with-q-lora)

**练习任务：**
1. 使用 LoRA 微调 GPT-2 生成特定风格文本
2. 组合多个 LoRA 实现风格+角色的混合

---

## 十、检查清单

```
□ LoRA = 低秩分解的增量更新
□ W = W₀ + BA，训练参数量大幅减少
□ r (秩) 越大越强，但也可能过拟合
□ alpha = 2r 是常用缩放因子
□ QLoRA = 4-bit 量化 + LoRA
□ PEFT 库简化 LoRA 实现
□ merge_and_unload() 合并权重
```

---

## 十一、下一课预告

**P4-11：MLflow 模型管理与实验跟踪**

---

_整理：小爪 🐾_
