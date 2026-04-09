# P2-11 Precision/Recall 与 F1 指标

> **时间**：45分钟  
> **目标**：深入理解分类评估指标，掌握 AUC/ROC 及其他关键指标

---

## 一、为什么需要评估指标？（10分钟）

**准确率的陷阱：**

```
假设患病率为 1% 的疾病检测：
- 总样本：10,000 人
- 患者：100 人
- 健康：9,900 人

如果模型全部预测为"健康"：
准确率 = 9,900 / 10,000 = 99%  （看起来很高！）

但实际上：召回率 = 0%，完全漏掉了所有患者！
```

---

## 二、混淆矩阵（15分钟）

**四种情况：**

```
                    预测结果
                  正例(P)    负例(N)
实际   正例(P)     TP        FN      ← FN = 漏检
情况   负例(N)     FP        TN      ← FP = 误报
```

**举例：猫狗分类**

| 情况 | 含义 | 例子 |
|------|------|------|
| TP | 预测为猫，实际是猫 | 正确识别 |
| TN | 预测为狗，实际是狗 | 正确拒绝 |
| FP | 预测为猫，实际是狗 | 误报 |
| FN | 预测为狗，实际是猫 | 漏检 |

---

## 三、核心指标公式（10分钟）

**1. Precision（精确率）**

```
Precision = TP / (TP + FP)
         = 预测为正例中真正例的比例
         = "我预测的有多准？"
```

**2. Recall（召回率）**

```
Recall = TP / (TP + FN)
       = 真正例中被正确预测的比例
       = "我找到了多少？"
```

**3. F1 Score（调和平均）**

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
   = 平衡精确率和召回率
```

**Precision vs Recall 的权衡：**

| 场景 | 重视 Precision | 重视 Recall |
|------|---------------|------------|
| 垃圾邮件检测 | ✅ | |
| 癌症筛查 | | ✅ |
| 推荐系统 | | ✅ |
| 搜索引擎 | ✅ | |

---

## 四、PR 曲线与 AP（5分钟）

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

# 计算不同阈值下的 PR 曲线
precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

# AP = PR 曲线下面积
ap = average_precision_score(y_true, y_scores)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, 'b-', linewidth=2, label=f'AP = {ap:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

---

## 五、ROC 曲线与 AUC（10分钟）

**ROC 曲线：**

```
TPR (True Positive Rate) = TP / (TP + FN) = Recall
FPR (False Positive Rate) = FP / (FP + TN)

ROC 曲线：TPR vs FPR 在不同阈值下的变化
```

```python
from sklearn.metrics import roc_curve, auc, roc_auc_score

# 计算 ROC 曲线
fpr, tpr, thresholds = roc_curve(y_true, y_scores)

# AUC = ROC 曲线下面积
auc_score = roc_auc_score(y_true, y_scores)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc_score:.3f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f'AUC = {auc_score:.4f}  (1.0 = 完美, 0.5 = 随机)')
```

**AUC 的物理意义：**

```
AUC = P(随机选择一个正例的分数 > 随机选择一个负例的分数)

- AUC = 1.0：完美分类器
- AUC = 0.9：非常好的分类器
- AUC = 0.5：随机猜测（和无区别）
- AUC < 0.5：比随机还差（反转预测即可）
```

---

## 六、综合实战（15分钟）

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, average_precision_score
)
import numpy as np
import matplotlib.pyplot as plt

# 生成不平衡数据集
X, y = make_classification(
    n_samples=1000, n_features=20, 
    weights=[0.9, 0.1],  # 90% 负例，10% 正例
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 训练模型
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_scores = model.predict_proba(X_test)[:, 1]

# 1. 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("混淆矩阵:")
print(cm)

# 2. 核心指标
print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"AUC:       {roc_auc_score(y_test, y_scores):.4f}")

# 3. 完整报告
print("\n分类报告:")
print(classification_report(y_test, y_pred, target_names=['负例', '正例']))

# 4. 绘制 ROC 和 PR 曲线
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ROC 曲线
fpr, tpr, _ = roc_curve(y_test, y_scores)
axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc(fpr, tpr):.3f}')
axes[0].plot([0, 1], [0, 1], 'k--')
axes[0].set_xlabel('FPR')
axes[0].set_ylabel('TPR')
axes[0].set_title('ROC Curve')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# PR 曲线
precision, recall, _ = precision_recall_curve(y_test, y_scores)
ap = average_precision_score(y_test, y_scores)
axes[1].plot(recall, precision, 'r-', linewidth=2, label=f'AP = {ap:.3f}')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curve')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 七、指标选择指南

```
┌─────────────────────────────────────────────────────────┐
│                      选择决策                            │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  数据平衡？  ─────否────→  使用 AUC / Average Precision  │
│     │                                                       │
│    是                                                       │
│     │                                                       │
│  多分类？  ─────是────→  使用 Macro/Micro F1              │
│     │                                                       │
│    否                                                       │
│     │                                                       │
│  重视漏检？  ─────是────→  Recall 优先                    │
│     │                                                       │
│    否                                                       │
│     │                                                       │
│  重视误报？  ─────是────→  Precision 优先                │
│     │                                                       │
│    否                                                       │
│     │                                                       │
│  两者平衡？  ─────────→  F1 Score                        │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 本节清单

```
✓ 理解混淆矩阵的四个关键概念
✓ 掌握 Precision、Recall、F1 的公式与意义
✓ 区分 Precision 和 Recall 的适用场景
✓ 理解 AUC/ROC 的物理意义
✓ 学会使用 sklearn 计算所有评估指标
✓ 学会根据场景选择合适的评估指标
```

---

## 下一课预习

**P2-12：超参数调优 Optuna**
- GridSearchCV 的局限性
- 贝叶斯优化原理
- Optuna 实战

---

_课后小测_
1. 如果癌症检测漏检（FN）的代价很高，应该优化什么指标？
2. AUC = 0.3 意味着什么？应该怎么处理？
