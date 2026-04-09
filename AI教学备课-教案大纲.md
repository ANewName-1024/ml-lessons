# AI 完整教学教案

> 适用对象：零基础学习者  
> 总课时：约 60 小时（可灵活安排）  
> 整理时间：2026-04-08  
> 整理人：小爪 🐾

---

## 📋 课程总览

| 阶段 | 课程名称 | 课时 | 核心技能 |
|------|----------|------|----------|
| **Phase 0** | 数学基础（选上） | 10h | 高等数学 / 线性代数 / 概率统计 |
| **Phase 1** | Python 编程入门 | 8h | Python 语法 / NumPy / Pandas |
| **Phase 2** | 机器学习基础 | 15h | 经典 ML 算法 / Scikit-learn |
| **Phase 3** | 深度学习基础 | 15h | PyTorch / CNN / RNN |
| **Phase 4** | 方向深入 | 12h+ | CV / NLP / LLM / Agent |
| **Phase 5** | 实战与项目 | 贯穿全程 | 论文复现 / Kaggle / 项目 |

---

## 📅 Phase 0：数学基础（10小时）

### 第1课：微积分基础（2.5h）

**教学目标：** 理解导数、偏导数、梯度概念

**内容：**
- 函数与极限
- 导数定义与几何意义
- 链式法则
- 偏导数与梯度
- 梯度下降法直观理解

**视频：** 3Blue1Brown《微积分的本质》https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr

**重点：** 梯度下降是机器学习核心，必须透彻理解

---

### 第2课：线性代数（3.5h）

**教学目标：** 理解向量、矩阵、空间变换

**内容：**
- 向量与向量空间
- 矩阵运算（加减乘）
- 矩阵的转置与逆
- 特征值与特征向量
- SVD 分解直观理解
- 线性变换与空间映射

**视频：** 3Blue1Brown《线性代数的本质》https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab

**重点：** 神经网络本质是空间变换，线性代数是基础中的基础

---

### 第3课：概率与统计（4h）

**教学目标：** 理解概率分布、期望、方差、贝叶斯

**内容：**
- 概率基础（条件概率 / 全概率 / 贝叶斯）
- 常见分布（正态 / 伯努利 / 二项 / 泊松）
- 期望值与方差
- 最大似然估计（MLE）
- 信息熵与交叉熵

**视频：** StatQuest https://statquest.org/

**重点：** 交叉熵是分类问题的核心损失函数

---

## 📅 Phase 1：Python 编程（8小时）

### 第4课：Python 基础（3h）

**教学目标：** 掌握 Python 基本语法

**内容：**
```
✅ 变量与数据类型
✅ 条件判断（if/elif/else）
✅ 循环（for / while）
✅ 函数定义（def / lambda）
✅ 列表 / 字典 / 集合
✅ 列表推导式
✅ 文件读写
✅ 异常处理
```

**练习：** LeetCode 简单题 5 道

**环境：** JupyterLab 搭建完成

---

### 第5课：NumPy 数值计算（2.5h）

**教学目标：** 掌握向量化计算

**内容：**
```
✅ 数组创建（arange / zeros / ones / random）
✅ 数组索引与切片
✅ 向量运算（加减乘除）
✅ 矩阵运算（dot / matmul / T）
✅ 广播机制
✅ 常用函数（sum / mean / std / max / argmax）
```

**练习：** 用 NumPy 实现矩阵乘法，对比循环与向量化速度

---

### 第6课：Pandas 数据处理（2.5h）

**教学目标：** 掌握数据清洗与探索

**内容：**
```
✅ Series 与 DataFrame
✅ 数据读取（CSV / Excel / JSON）
✅ 数据选择（loc / iloc / 条件筛选）
✅ 缺失值处理
✅ 数据合并（concat / merge）
✅ 分组聚合（groupby）
✅ 数据可视化（matplotlib 集成）
```

**练习：** Kaggle 入门数据集探索（Titanic 或房价预测）

---

## 📅 Phase 2：机器学习基础（15小时）

### 第7课：机器学习概述（1.5h）

**教学目标：** 理解 ML 核心概念

**内容：**
- 什么是机器学习
- 监督 / 无监督 / 强化学习 区别
- 训练集 / 验证集 / 测试集
- 偏差-方差权衡（Bias-Variance Tradeoff）
- 过拟合与欠拟合
- 奥卡姆剃刀原则

**案例：** 用房价预测引出回归问题，用猫狗分类引出分类问题

---

### 第8课：线性回归（3h）

**教学目标：** 掌握线性回归原理与实现

**内容：**
```
✅ 线性回归假设
✅ 损失函数（MSE 均方误差）
✅ 正规方程求解（闭式解）
✅ 梯度下降求解
✅ 多项式回归
✅ 正则化（L1 Lasso / L2 Ridge）
✅ 评估指标（MSE / RMSE / MAE / R²）
```

**视频：** 吴恩达 ML 课程第 1-2 周

**代码：** 用 NumPy 从零实现线性回归，对比 Scikit-learn

**作业：** 波士顿房价预测（Kaggle 入门级）

---

### 第9课：逻辑回归（3h）

**教学目标：** 掌握分类问题核心算法

**内容：**
```
✅ Sigmoid 函数
✅ 逻辑回归假设
✅ 交叉熵损失函数（Binary Cross-Entropy）
✅ 梯度下降
✅ 决策边界
✅ 多元分类（One-vs-All / Softmax）
✅ 精确率 / 召回率 / F1 / AUC
```

**代码：** 用逻辑回归实现鸢尾花分类

**作业：** Kaggle 泰坦尼克生存预测

---

### 第10课：决策树与随机森林（2.5h）

**教学目标：** 掌握树模型核心原理

**内容：**
```
✅ 信息熵与信息增益
✅ ID3 / C4.5 / CART 算法
✅ 决策树剪枝
✅ 集成学习（Bagging / Boosting）
✅ 随机森林原理
✅ XGBoost / LightGBM 介绍
```

**代码：** 用 Scikit-learn 实现决策树与随机森林

---

### 第11课：支持向量机 SVM（2h）

**教学目标：** 理解 SVM 核函数与最大间隔

**内容：**
```
✅ 最大间隔分类器
✅ 硬间隔与软间隔
✅ 核函数（线性 / 多项式 / RBF）
✅ SMO 算法概述
✅ SVM 回归
```

**代码：** 用 SVM 实现鸢尾花分类，对比不同核函数效果

---

### 第12课：无监督学习（3h）

**教学目标：** 掌握聚类与降维

**内容：**
```
【聚类】
✅ K-Means 算法
✅ 肘部法则（Elbow Method）
✅ 层次聚类
✅ DBSCAN

【降维】
✅ PCA 主成分分析（几何直观）
✅ t-SNE 可视化
✅ LDA 线性判别分析
```

**代码：** K-Means 实现图像压缩；PCA 实现数据降维可视化

**作业：** 用聚类对手写数字数据集分类

---

## 📅 Phase 3：深度学习（15小时）

### 第13课：神经网络基础（3h）

**教学目标：** 理解 MLP 与反向传播

**内容：**
```
✅ 感知机（Perceptron）
✅ 激活函数（Sigmoid / ReLU / Tanh / Softmax）
✅ 多层感知机（MLP）架构
✅ 前向传播（Forward Propagation）
✅ 反向传播（Back Propagation）直观理解
✅ 梯度消失与梯度爆炸
✅ Batch Norm / Dropout
```

**视频：** 吴恩达 DL 课程第 1-2 周

**代码：** 用 NumPy 从零实现一个 MLP（手写数字识别）

---

### 第14课：PyTorch 框架（3h）

**教学目标：** 掌握 PyTorch 开发流程

**内容：**
```
✅ 张量（Tensor）操作
✅ 自动微分（autograd）
✅ 数据加载（Dataset / DataLoader）
✅ 模型定义（nn.Module）
✅ 训练循环
✅ GPU 加速（.cuda() / .to('cuda')）
✅ 保存与加载模型
```

**代码：** 用 PyTorch 重写 MLP，对比 NumPy 版本

**环境：** RTX 5070 GPU 支持（CUDA 版待安装）

---

### 第15课：卷积神经网络 CNN（3h）

**教学目标：** 掌握 CNN 核心原理

**内容：**
```
✅ 卷积操作（Convolution）
✅ 池化操作（Max Pool / Avg Pool）
✅ 通道（Channels）概念
✅ LeNet / AlexNet / VGG / ResNet 演变
✅ 经典 CNN 架构解读
✅ 数据增强（Data Augmentation）
✅ 迁移学习（Transfer Learning）
```

**视频：** CS231n https://cs231n.stanford.edu/

**代码：** 用 PyTorch 实现 CIFAR-10 图像分类

**作业：** 用迁移学习对猫狗分类（预训练 ResNet）

---

### 第16课：循环神经网络 RNN（3h）

**教学目标：** 掌握序列建模方法

**内容：**
```
✅ 序列数据处理
✅ RNN 结构与展开图
✅ BPTT（时间反向传播）
✅ 梯度消失问题
✅ LSTM（长短期记忆网络）
✅ GRU（Gated Recurrent Unit）
✅ 双向 RNN
✅ Seq2Seq 架构
```

**代码：** 用 LSTM 实现文本生成（字符级）

---

### 第17课：注意力机制与 Transformer（3h）

**教学目标：** 理解现代 NLP 核心

**内容：**
```
✅ Seq2Seq 注意力机制
✅ Self-Attention 自注意力
✅ 多头注意力（Multi-Head Attention）
✅ Transformer 架构
✅ 位置编码（Positional Encoding）
✅ BERT / GPT 核心原理
```

**视频：** CS224n https://web.stanford.edu/class/cs224n/

**代码：** 从零实现 Self-Attention，理解 Query/Key/Value

---

## 📅 Phase 4：方向深入（12小时+）

### 方向 A：计算机视觉 CV（4h）

```
✅ 目标检测（YOLO / Faster R-CNN）
✅ 语义分割（FCN / U-Net）
✅ 目标追踪（SORT / DeepSORT）
✅ GAN 生成对抗网络
✅ Diffusion Model 扩散模型
✅ 实战：用 YOLO 做目标检测
```

---

### 方向 B：自然语言处理 NLP（4h）

```
✅ 文本分类（TextCNN / BERT）
✅ 命名实体识别（NER）
✅ 序列标注（BiLSTM-CRF）
✅ 文本生成（RNN / GPT）
✅ 实战：构建问答系统
```

---

### 方向 C：大语言模型 LLM（4h+）

```
✅ GPT 系列演进（GPT-2 / GPT-3 / GPT-4）
✅ LLaMA / ChatGLM 开源模型
✅ Prompt Engineering（提示词工程）
✅ Fine-tuning（LoRA / QLoRA）
✅ RAG（检索增强生成）
✅ LangChain / LlamaIndex 实践
✅ Agent 构建（工具调用 / 记忆）
✅ Ollama 本地部署
```

---

## 📅 Phase 5：实战项目（贯穿全程）

### 项目列表

| 项目 | 阶段 | 难度 | 数据集 |
|------|------|------|--------|
| 波士顿房价预测 | Phase 2 | ⭐ | 内置 |
| 泰坦尼克生存预测 | Phase 2 | ⭐ | Kaggle |
| 手写数字识别（NumPy） | Phase 3 | ⭐⭐ | MNIST |
| CIFAR-10 图像分类 | Phase 3 | ⭐⭐ | CIFAR-10 |
| 猫狗图像分类（迁移学习） | Phase 3 | ⭐⭐ | Kaggle |
| 文本生成（LSTM） | Phase 3 | ⭐⭐ | Shakespeare |
| 情感分析（BERT） | Phase 4 | ⭐⭐⭐ | IMDB |
| 聊天机器人（RAG+LangChain） | Phase 4 | ⭐⭐⭐ | 自定义 |
| Kaggle 竞赛实战 | Phase 5 | ⭐⭐⭐ | Kaggle |

---

## 📊 评估方式

| 类型 | 占比 | 说明 |
|------|------|------|
| 课后作业 | 40% | 每课后 2-3 道编程题 |
| 项目报告 | 30% | Phase 5 任选一个项目提交 |
| 期末考试 | 30% | 笔试（概念 + 推导） |

---

## 🛠️ 教学工具清单

| 工具 | 用途 |
|------|------|
| JupyterLab | 代码教学（已安装） |
| Google Colab | GPU 算力补充 |
| GitHub | 代码管理 |
| LeetCode / Kaggle | 练习平台 |
| 飞书 | 作业提交与答疑 |

---

## 📚 参考教材

| 书籍 | 说明 |
|------|------|
| 《动手学深度学习》D2L | 必读，PyTorch 版 |
| 《机器学习》周志华（西瓜书） | 理论参考 |
| 《统计学习方法》李航 | 算法推导 |
| 《Deep Learning》花书 | 深度学习理论 |

---

_整理：小爪 🐾 | 魏超 AI 学习教案_
