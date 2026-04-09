# P2-12：超参数调优 — GridSearchCV 与 Optuna

> **时长**：60分钟  
> **目标**：掌握系统性调参方法

---

## 一、为什么需要超参数调优（10分钟）

```python
# 超参数 vs 参数
# 参数：由模型从数据中学习得到
# 超参数：人为设定，控制模型结构/训练过程

# 例如：
# - 学习率 (lr) → 超参数
# - 决策树深度 (max_depth) → 超参数
# - 神经网络权重 → 参数（从数据学习）

# 不合适的超参数会导致：
# - 过拟合（太复杂）
# - 欠拟合（太简单）
```

---

## 二、GridSearchCV 暴力搜索（20分钟）

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import numpy as np

# 生成数据
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

# 定义模型
rf = RandomForestClassifier(random_state=42)

# 定义搜索空间
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7, None],
    'min_samples_split': [2, 5, 10]
}

# GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,              # 5折交叉验证
    scoring='f1',      # 优化目标
    n_jobs=-1,         # 使用所有CPU核心
    verbose=1
)

grid_search.fit(X, y)

print(f"最优参数: {grid_search.best_params_}")
print(f"最优 F1: {grid_search.best_score_:.4f}")

# 查看所有结果
results_df = pd.DataFrame(grid_search.cv_results_)
print(results_df[['params', 'mean_test_score', 'std_test_score', 'rank_test_score']].sort_values('rank_test_score').head(10))
```

**GridSearchCV 优缺点：**
```
✓ 简单直接，全面搜索
✓ 保证找到搜索范围内的最优解
✗ 维度灾难：参数多了组合爆炸
✗ 无法利用之前的实验结果
```

---

## 三、RandomizedSearchCV 随机搜索（10分钟）

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

# 定义搜索空间（使用分布）
param_dist = {
    'n_estimators': randint(50, 300),
    'max_depth': [3, 5, 7, None],
    'min_samples_split': randint(2, 20),
    'learning_rate': uniform(0.01, 0.3)
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=50,         # 随机搜索50次
    cv=5,
    scoring='f1',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X, y)
print(f"最优参数: {random_search.best_params_}")
```

**随机搜索的优势：**
```
在同等预算下，随机搜索往往比网格搜索效果好
原因：多个参数中只有少数几个关键参数
随机搜索更有可能探索到关键参数的范围
```

---

## 四、Optuna 贝叶斯优化（25分钟）

```python
# pip install optuna
import optuna
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    # 定义搜索空间
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0)
    }
    
    model = GradientBoostingClassifier(**params, random_state=42)
    scores = cross_val_score(model, X, y, cv=5, scoring='f1', n_jobs=-1)
    return scores.mean()

# 运行优化
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler())
study.optimize(objective, n_trials=100, show_progress_bar=True)

print(f"最优参数: {study.best_params}")
print(f"最优 F1: {study.best_value:.4f}")

# 可视化
optuna.visualization.plot_optimization_history(study).show()
optuna.visualization.plot_parallel_coordinate(study).show()
optuna.visualization.plot_param_importances(study).show()
```

**Optuna 的优势：**
```
✓ 贝叶斯优化：利用历史结果指导搜索
✓ 支持早停（pruning）：不 promising 的 trial 直接跳过
✓ 搜索效率高：100次可能比GridSearchCV的1000次更有效
✓ 自动可视化：优化历史、参数重要性一目了然
```

---

## 五、实战：调优 XGBoost（15分钟）

```python
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

def objective_xgb(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = xgb.XGBClassifier(**params, random_state=42, use_label_encoder=False, eval_metric='logloss')
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        scores.append(f1_score(y_val, model.predict(X_val)))
    
    return np.mean(scores)

study = optuna.create_study(direction='maximize')
study.optimize(objective_xgb, n_trials=50)
```

---

## 六、调参策略总结

| 方法 | 适用场景 | 搜索效率 |
|------|----------|----------|
| GridSearchCV | 参数少（≤3个）、穷举搜索 | 低 |
| RandomizedSearchCV | 参数多、预算有限 | 中 |
| Optuna | 复杂搜索空间、需高效搜索 | 高 |

**调参顺序建议：**
```
1. 先用随机搜索摸清参数大致范围
2. 再用 Optuna 精细调优
3. 最后用网格搜索确认最优
```

---

## 七、Kaggle 练习指引

**推荐 Kaggle 竞赛：**
- [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- [Santander Customer Transaction Prediction](https://www.kaggle.com/competitions/santander-customer-transaction-prediction)

**练习任务：**
1. 使用 Optuna 调优 LightGBM/XGBoost
2. 绘制优化历史曲线
3. 分析参数重要性

---

## 八、检查清单

```
□ GridSearchCV：穷举搜索，参数少时用
□ RandomizedSearchCV：随机搜索，效率高
□ Optuna：贝叶斯优化，支持早停，最推荐
□ cv=5：5折交叉验证评估模型
□ 先粗搜索，再精调优
```

---

## 九、下一课预告

**P3-01：感知机到 MLP — 神经网络基础**

---

_整理：小爪 🐾_
