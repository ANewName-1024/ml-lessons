# P4-09：RLHF 与 Alignment 基础

> **时长**：90分钟  
> **目标**：理解 RLHF 的原理和训练流程

---

## 一、为什么需要 RLHF？（15分钟）

```
LLM 的问题：
- 只会续写（next token prediction）
- 可能生成有害/错误内容
- 不知道什么是对人类"有用"的

RLHF 的核心思想：
让模型学习人类的偏好，而不是仅仅预测下一个词

Alignment = 让 AI 行为符合人类意图和价值观
```

---

## 二、RLHF 三步流程（30分钟）

```
Step 1: SFT (Supervised Fine-Tuning)
        让模型学习"什么样的回答是好的"
        
Step 2: Reward Model Training
        训练一个奖励模型来评价回答质量
        
Step 3: RL Fine-Tuning (PPO)
        用奖励模型来优化 LLM
```

---

## 三、Step 1: SFT 有监督微调（10分钟）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer

model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 准备数据格式
def format_prompt(prompt, response):
    return f"""### Question
{prompt}

### Answer
{response}"""

# SFT 训练
training_args = TrainingArguments(
    output_dir="./sft_model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    fp16=True,
    logging_steps=10,
    save_steps=500,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=sft_dataset,
    tokenizer=tokenizer,
)

trainer.train()
```

---

## 四、Step 2: Reward Model 奖励模型（20分钟）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

class RewardModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        # 输出层改为预测奖励值
        self.value_head = nn.Linear(base_model.config.hidden_size, 1)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        # 取最后一个 token 的隐藏状态预测奖励
        hidden = outputs.hidden_states[-1][:, -1, :]
        reward = self.value_head(hidden)
        return reward

# 训练数据：同一个问题的两个回答 + 偏好标签
# chosen_response > rejected_response
def reward_loss(reward_chosen, reward_rejected):
    """
    奖励模型损失：让 chosen 的奖励高于 rejected
    """
    return -torch.log(torch.sigmoid(reward_chosen - reward_rejected)).mean()

# 训练循环
for batch in dataloader:
    chosen_ids, chosen_mask, chosen_reward = model(batch['chosen_ids'], batch['chosen_mask'])
    rejected_ids, rejected_mask, rejected_reward = model(batch['rejected_ids'], batch['rejected_mask'])
    
    loss = reward_loss(chosen_reward, rejected_reward)
    loss.backward()
    optimizer.step()
```

---

## 五、Step 3: PPO 强化学习优化（25分钟）

```python
from trl import PPOTrainer, PPOConfig

# PPO 配置
ppo_config = PPOConfig(
    model_name=base_model_name,
    learning_rate=1.4e-5,
    ppo_epochs=4,
    mini_batch_size=4,
    batch_size=16,
)

# 初始化 PPO Trainer
ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=sft_model,
    ref_model=ref_model,  # 用于 KL 散度约束
    tokenizer=tokenizer,
)

# 收集 experiences
query_tensors = [tokenizer(q, return_tensors="pt")["input_ids"] for q in queries]

response_tensors = []
for query in query_tensors:
    # 从当前策略采样 response
    gen = generate_response(query)
    response_tensors.append(gen)

# 计算奖励
rewards = [reward_model(q, r) for q, r in zip(query_tensors, response_tensors)]

# PPO 更新
stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
```

**PPO 关键公式：**
```
PPO Loss = -min(r(θ) * A, clip(r(θ), 1-ε, 1+ε) * A)

其中：
- r(θ) = 新策略 / 旧策略的概率比
- A = 优势函数 (advantage)
- clip 防止更新过大

额外约束：KL(π_θ || π_ref) 防止偏离 SFT 模型太远
```

---

## 六、Kullback-Leibler 散度约束（10分钟）

```python
def kl_penalty(log_probs, ref_log_probs, action_mask):
    """
    KL 散度惩罚：限制新策略不要偏离参考策略太远
    """
    kl = (torch.exp(log_probs - ref_log_probs) * (log_probs - ref_log_probs))
    return (kl * action_mask).sum() / action_mask.sum()

# 总损失
total_loss = reward_loss + kl_coef * kl_penalty
```

---

## 七、DPO (Direct Preference Optimization)（15分钟）

```python
# DPO：直接优化偏好，无需 Reward Model 和 PPO

def dpo_loss(policy_chosen_logps, policy_rejected_logps, 
             ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """
    DPO 损失函数
    """
    # 计算 log 概率比
    chosen_ratio = policy_chosen_logps - ref_chosen_logps
    rejected_ratio = policy_rejected_logps - ref_rejected_logps
    
    # DPO 损失
    loss = -torch.log(torch.sigmoid(beta * (chosen_ratio - rejected_ratio))).mean()
    
    return loss

# 训练循环（更简单）
for batch in dpo_dataloader:
    # 计算策略 log probs
    policy_chosen = model(batch['chosen_ids'])
    policy_rejected = model(batch['rejected_ids'])
    
    # 计算参考模型 log probs
    with torch.no_grad():
        ref_chosen = ref_model(batch['chosen_ids'])
        ref_rejected = ref_model(batch['rejected_ids'])
    
    loss = dpo_loss(
        policy_chosen, policy_rejected,
        ref_chosen, ref_rejected
    )
    
    loss.backward()
    optimizer.step()
```

---

## 八、RLHF vs DPO 对比

| 方面 | RLHF (PPO) | DPO |
|------|------------|-----|
| 训练稳定性 | 复杂（三个模型） | 简单（两个模型） |
| 样本效率 | 较低 | 较高 |
| 奖励模型 | 需要单独训练 | 不需要 |
| 计算资源 | 高 | 中等 |
| 效果 | 成熟稳定 | 新方法，效果接近 |

---

## 九、检查清单

```
□ RLHF = SFT + Reward Model + PPO
□ SFT：让模型学习"什么是好回答"
□ Reward Model：学习人类偏好
□ PPO：用奖励优化，同时约束 KL 散度
□ DPO：简化版本，直接优化偏好
□ Alignment：让模型符合人类价值观
```

---

## 十、下一课预告

**P4-10：LoRA / QLoRA 微调方法**

---

_整理：小爪 🐾_
