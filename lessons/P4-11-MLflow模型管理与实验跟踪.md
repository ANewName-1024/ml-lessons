# P4-11：MLflow 模型管理与实验跟踪

> **时长**：60分钟  
> **目标**：掌握 MLflow 进行实验管理和模型生命周期管理

---

## 一、MLflow 四大组件（10分钟）

```
MLflow 包含四大组件：

1. MLflow Tracking - 记录实验参数、指标、模型
2. MLflow Projects - 可复现的项目打包格式
3. MLflow Models - 统一模型格式，支持多框架部署
4. MLflow Registry - 模型版本管理和阶段转换
```

---

## 二、MLflow Tracking（25分钟）

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# 设置跟踪服务器（可选，默认 local）
mlflow.set_tracking_uri("http://localhost:5000")

# 开始实验
mlflow.set_experiment("RandomForest_Experiment")

# 训练并记录
with mlflow.start_run(run_name="rf_run_01"):
    # 记录参数
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("min_samples_split", 5)
    
    # 生成数据
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # 训练
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 记录指标
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("test_samples", len(y_test))
    
    # 记录模型
    mlflow.sklearn.log_model(model, "random_forest_model")
    
    # 记录特征重要性
    import pandas as pd
    importance_df = pd.DataFrame({
        "feature": [f"feat_{i}" for i in range(20)],
        "importance": model.feature_importances_
    })
    importance_df.to_csv("feature_importance.csv", index=False)
    mlflow.log_artifact("feature_importance.csv")
    
    print(f"Run ID: {mlflow.active_run().info.run_id}")
    print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")
```

---

## 三、自动日志记录（10分钟）

```python
# 启用自动日志（更简单）
mlflow.sklearn.autolog()

# 之后只需训练模型，MLflow 自动记录
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 预测
score = model.score(X_test, y_test)
print(f"Test score: {score:.4f}")
# 自动记录：参数、指标、模型
```

---

## 四、PyTorch + MLflow（15分钟）

```python
import mlflow.pytorch
import torch
import torch.nn as nn

# 自动日志 PyTorch
mlflow.pytorch.autolog()

with mlflow.start_run(run_name="pytorch_mlp"):
    # 简单 MLP
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 训练循环
    for epoch in range(10):
        # ... training code ...
        mlflow.log_metric("epoch", epoch)
    
    # 记录模型
    mlflow.pytorch.log_model(model, "mlp_model")
```

---

## 五、MLflow UI（5分钟）

```python
# 启动 MLflow UI
# 在终端运行: mlflow ui --backend-store-uri sqlite:///mlflow.db

# 或者用 Python 启动
import mlflow
mlflow ui --backend-store-uri "sqlite:///mlflow.db"
```

**MLflow UI 功能：**
```
- 查看所有实验和运行
- 对比不同运行的参数和指标
- 查看模型和 artifacts
- 搜索和过滤
```

---

## 六、模型注册与版本管理（15分钟）

```python
# 注册模型
model_uri = "runs:/<run_id>/random_forest_model"
model_name = "RandomForest_Classifier"

# 注册到模型注册表
registered_model = mlflow.register_model(model_uri, model_name)
print(f"Registered model: {registered_model.name}, version: {registered_model.version}")

# 加载注册的模型
loaded_model = mlflow.pyfunc.load_model(f"models:/{model_name}/1")

# 模型版本阶段转换
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name=model_name,
    version=1,
    stage="Production"  # Staging, Production, Archived
)

# 获取最新 Production 模型
production_model = mlflow.pyfunc.load_model(f"models:/{model_name}/Production")
```

---

## 七、MLflow Projects（10分钟）

```python
# MLproject 文件格式
"""
name: my_ml_project

conda_env: conda.yaml

entry_points:
  main:
    command: "python train.py --data-path {data_path} --epochs {epochs}"
  validate:
    command: "python validate.py --model-path {model_path}"

parameters:
  data_path: path
  epochs: int
  learning_rate: float
"""

# 运行项目
# mlflow run . -P data_path=/data -P epochs=10

# 或指定 URI
# mlflow run https://github.com/mlflow/mlflow-example -P alpha=0.5
```

---

## 八、完整实验跟踪示例（10分钟）

```python
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score

# 加载数据
iris = load_iris()
X, y = iris.data, iris.target

# 实验
mlflow.set_experiment("Classifier_Comparison")

models = {
    "LogisticRegression": LogisticRegression(max_iter=200),
    "DecisionTree": DecisionTreeClassifier(max_depth=5),
    "RandomForest": RandomForestClassifier(n_estimators=100),
}

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        # 交叉验证
        cv_scores = cross_val_score(model, X, y, cv=5)
        
        # 记录
        mlflow.log_param("model_type", name)
        mlflow.log_metric("cv_mean", cv_scores.mean())
        mlflow.log_metric("cv_std", cv_scores.std())
        
        # 训练并记录模型
        model.fit(X, y)
        mlflow.sklearn.log_model(model, name)
        
        print(f"{name}: CV={cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
```

---

## 九、检查清单

```
□ mlflow.start_run() 开始一次实验
□ log_param() 记录参数
□ log_metric() 记录指标
□ log_model() / log_artifact() 记录模型和文件
□ mlflow.sklearn.autolog() 自动记录 sklearn
□ mlflow.pytorch.autolog() 自动记录 PyTorch
□ 模型注册表：版本管理、阶段转换
```

---

## 十、下一课预告

**P4-12：FastAPI / TensorFlow Serving 模型部署**

---

_整理：小爪 🐾_
