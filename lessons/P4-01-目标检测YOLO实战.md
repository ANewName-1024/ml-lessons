# P4-01：CV 目标检测 YOLO 实战

> **时长**：90分钟  
> **目标**：学会用 YOLO 做目标检测

---

## 一、YOLO 原理速览（15分钟）

```
YOLO = You Only Look Once
核心：一阶段检测，直接从图像预测边界框+类别
```

---

## 二、安装 YOLO（10分钟）

```bash
pip install ultralytics
```

---

## 三、目标检测实战（40分钟）

```python
from ultralytics import YOLO

# 方式1：预训练模型
model = YOLO('yolov8n.pt')

# 预测图片
results = model('https://ultralytics.com/images/bus.jpg')
results[0].show()  # 显示结果

# 预测视频
results = model('video.mp4')
results[0].save('output.mp4')

# 预测摄像头
results = model(0)  # 摄像头ID=0
```

---

## 四、自定义数据集训练（25分钟）

```python
# 训练自定义数据集
model = YOLO('yolov8n.pt')

results = model.train(
    data='dataset.yaml',  # 数据集配置
    epochs=50,
    imgsz=640,
    batch=8,
    name='my_model'
)

# 验证
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")
```

---

## 五、导出部署（15分钟）

```python
# 导出为 ONNX
model.export(format='onnx')

# 导出为 TensorRT（GPU加速）
model.export(format='engine')
```

---

## 六、检查清单

```
□ YOLO 预测图片/视频
□ 知道数据集格式（YAML）
□ 会训练自定义数据集
□ 会导出 ONNX/TensorRT
```

---

## 七、下一课预告

**P4-02：NLP 文本分类与 BERT 微调**

---

_整理：小爪 🐾_
