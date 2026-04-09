# P1-07：Pandas 数据清洗与探索

> **时长**：90分钟  
> **目标**：掌握 Pandas 数据处理，为 ML 准备干净数据

---

## 一、Series 与 DataFrame（15分钟）

```python
import pandas as pd
import numpy as np

# Series = 一维带标签数组
s = pd.Series([10, 20, 30], index=['北京', '上海', '广州'])
print(s['北京'])  # 10

# DataFrame = 二维表格
df = pd.DataFrame({
    '城市': ['北京', '上海', '广州', '深圳'],
    '人口': [2154, 2487, 1530, 1756],
    'GDP': [35371, 38155, 23628, 26927]
})
print(df.head(2))
print(df.shape)  # (4, 3)
print(df.columns)  # 列名
```

---

## 二、数据选择（15分钟）

```python
# 列选择
df['城市']             # 单列 → Series
df[['城市', 'GDP']]    # 多列 → DataFrame

# 行选择
df.iloc[0]            # 按位置（第1行）
df.loc[0]             # 按标签

# 条件筛选（最重要！）
df[df['人口'] > 2000]              # 人口 > 2000 的城市
df[(df['GDP'] > 30000) & (df['人口'] > 2000)]  # AND 条件
df[df['城市'].str.contains('北')]   # 包含"北"的城市
```

---

## 三、数据清洗（20分钟）

```python
# 创建有问题的 DataFrame
df = pd.DataFrame({
    '姓名': ['张三', '李四', None, '张三'],
    '年龄': [25, -1, 30, 28],
    '收入': [8000, 10000, None, 12000]
})

# 缺失值处理
df.isnull().sum()      # 每列缺失数
df.dropna()            # 删除有缺失的行
df.fillna(df.mean())   # 用均值填充

# 重复值
df.drop_duplicates()   # 删除重复行

# 异常值
df['年龄'] = df['年龄'].replace(-1, np.nan)
df['年龄'] = df['年龄'].clip(lower=0, upper=150)  # 限制范围
```

---

## 四、分组聚合（15分钟）

```python
# 按组统计
df.groupby('城市').mean()
df.groupby('班级')['成绩'].agg(['mean', 'max', 'min'])
```

---

## 五、数据可视化（10分钟）

```python
import matplotlib.pyplot as plt

df.plot(x='城市', y='GDP', kind='bar')
plt.tight_layout()
plt.show()
```

---

## 六、检查清单

```
□ 会创建 Series 和 DataFrame
□ 掌握条件筛选
□ 知道处理缺失值的方法
□ 会用 groupby 聚合
```

---

## 七、下一课预告

**P2-01：机器学习概念与分类**
- 监督 / 无监督 / 强化学习
- 训练 / 测试集划分
- 过拟合与欠拟合

---

_整理：小爪 🐾_
