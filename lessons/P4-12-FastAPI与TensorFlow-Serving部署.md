# P4-12：FastAPI / TensorFlow Serving 模型部署

> **时长**：90分钟  
> **目标**：掌握多种模型部署方法

---

## 一、模型保存与加载（15分钟）

```python
import torch
import torch.nn as nn

# PyTorch 完整模型保存
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
    'loss': loss,
}, 'checkpoint.pth')

# 加载
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

# 只保存权重（更小更快）
torch.save(model.state_dict(), 'model_weights.pth')

# HuggingFace 格式
model.save_pretrained('./my_model')
tokenizer.save_pretrained('./my_model')

# ONNX 导出
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)
```

---

## 二、FastAPI 基础（20分钟）

```python
# pip install fastapi uvicorn pydantic

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import torch

app = FastAPI(title="ML Model API", version="1.0")

# 加载模型（全局）
model = None

@app.on_event("startup")
async def load_model():
    global model
    model = torch.load('model_weights.pth')
    model.eval()

# 定义请求格式
class PredictRequest(BaseModel):
    text: str
    max_length: int = 100

class PredictResponse(BaseModel):
    prediction: str
    confidence: float

# GET 请求
@app.get("/")
async def root():
    return {"message": "ML Model API", "version": "1.0"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

# POST 请求
@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    # 推理
    with torch.no_grad():
        output = model.generate(request.text, max_length=request.max_length)
    
    prediction = tokenizer.decode(output[0])
    confidence = torch.softmax(output.scores[0], dim=-1).max().item()
    
    return PredictResponse(prediction=prediction, confidence=confidence)

# 启动服务
# uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 三、异步推理与批处理（15分钟）

```python
from fastapi import BackgroundTasks
import asyncio

# 异步处理
@app.post("/predict_async")
async def predict_async(request: PredictRequest):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, sync_predict, request.text)
    return result

# 批处理
batch_results = {}

@app.post("/predict_batch")
async def predict_batch(texts: List[str]):
    batch_id = len(batch_results)
    batch_results[batch_id] = texts
    
    # 后台处理
    asyncio.create_task(process_batch(batch_id))
    
    return {"batch_id": batch_id, "status": "processing"}

async def process_batch(batch_id: int):
    texts = batch_results[batch_id]
    results = []
    
    # 分批推理
    for text in texts:
        result = model.predict(text)
        results.append(result)
    
    batch_results[f"{batch_id}_results"] = results

@app.get("/batch_result/{batch_id}")
async def get_batch_result(batch_id: int):
    results = batch_results.get(f"{batch_id}_results")
    if results is None:
        return {"status": "processing"}
    return {"status": "done", "results": results}
```

---

## 四、TensorFlow Serving（20分钟）

```python
# 1. 导出 TensorFlow 模型
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model.save('saved_model/my_model/1')  # 版本号 1

# 2. 启动 TensorFlow Serving
# docker run -p 8501:8501 \
#   --mount type=bind,source=$(pwd)/saved_model,target=/models/my_model \
#   -e MODEL_NAME=my_model \
#   tensorflow/serving

# 3. REST API 调用
import requests
import json

# 预测
data = json.dumps({
    "signature_name": "serving_default",
    "instances": [[[0.1] * 784]]  # batch of 1
})

response = requests.post(
    'http://localhost:8501/v1/models/my_model:predict',
    data=data,
    headers={"Content-Type": "application/json"}
)

predictions = response.json()['predictions']
print(f"预测结果: {predictions}")
```

---

## 五、ONNX Runtime 推理（15分钟）

```python
# pip install onnxruntime

import onnxruntime as ort
import numpy as np

# 创建 session
session = ort.InferenceSession("model.onnx")

# 获取输入输出名
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# 推理
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
output = session.run([output_name], {input_name: input_data})

print(f"输出形状: {output[0].shape}")

# GPU 加速
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session_gpu = ort.InferenceSession("model.onnx", sess_options, providers=['CUDAExecutionProvider'])
```

---

## 六、Docker 部署（15分钟）

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install -r requirements.txt

# 复制模型
COPY model.pth /app/

# 复制代码
COPY app.py /app/

# 暴露端口
EXPOSE 8000

# 启动
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# 构建和运行
docker build -t my-ml-api .
docker run -p 8000:8000 --gpus all my-ml-api
```

**docker-compose.yml:**
```yaml
version: '3'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

---

## 七、部署检查清单

```
□ torch.save / load_state_dict
□ torch.onnx.export 跨框架导出
□ FastAPI @app.post 创建 API
□ uvicorn 启动服务
□ TensorFlow Serving Docker 部署
□ ONNX Runtime 高性能推理
□ GPU 加速：--gpus all
```

---

## 🎉 全部 52 课课程制作完成！

---

## 课程总结

| Phase | 课程数 | 时长 |
|-------|--------|------|
| Phase 0 数学基础 | 8课 | ~12h |
| Phase 1 Python | 7课 | ~10h |
| Phase 2 机器学习 | 12课 | ~18h |
| Phase 3 深度学习 | 12课 | ~18h |
| Phase 4 方向深入 | 12课 | ~15h |
| **总计** | **52课** | **~73h** |

---

_整理：小爪 🐾_
