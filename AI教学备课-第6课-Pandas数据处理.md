# 第6课：Pandas 数据处理（2.5小时）

> 课时：2.5小时  
> 教学目标：掌握 Pandas 数据清洗与探索，为机器学习准备干净数据

---

## 一、教学内容

### 1.1 数据结构：Series 与 DataFrame（20分钟）

```python
import pandas as pd
import numpy as np

# Series = 一维带标签数组
s = pd.Series([10, 20, 30, 40], index=['北京', '上海', '广州', '深圳'])
print(s)
# 北京    10
# 上海    20
# 广州    30
# 深圳    40
# dtype: int64

print(s['上海'])   # 20
print(s.values)   # [10, 20, 30, 40]
print(s.index)    # Index(['北京', '上海', '广州', '深圳'])

# DataFrame = 二维表格（Excel/数据库表）
df = pd.DataFrame({
    '城市': ['北京', '上海', '广州', '深圳'],
    '人口': [2154, 2487, 1530, 1756],  # 万
    'GDP': [35371, 38155, 23628, 26927],  # 亿元
    '均价': [6.5, 5.8, 3.2, 5.1]  # 万/平
})

print(df)
print(df.shape)   # (4, 4)
print(df.columns) # 列名
print(df.dtypes)  # 每列数据类型
```

---

### 1.2 数据读取与保存（20分钟）

```python
# 读取 CSV（最常用）
df = pd.read_csv('data.csv')

# 读取 Excel
df = pd.read_excel('data.xlsx', sheet_name='Sheet1')

# 读取 JSON
df = pd.read_json('data.json')

# 读取 SQL（需要 sqlalchemy）
# from sqlalchemy import create_engine
# engine = create_engine('sqlite:///:memory:')
# df = pd.read_sql('SELECT * FROM table', engine)

# 保存
df.to_csv('output.csv', index=False)  # index=False 不保存行索引
df.to_excel('output.xlsx', index=False)
df.to_json('output.json', force_ascii=False)

# 查看数据（前几行）
df.head()      # 前5行
df.tail()      # 后5行
df.sample(5)   # 随机5行
df.info()      # 数据概览（类型、缺失）
df.describe()  # 数值列统计（均值、标准差、分位数）
```

---

### 1.3 数据选择（30分钟）

```python
df = pd.DataFrame({
    '姓名': ['张三', '李四', '王五', '赵六'],
    '数学': [85, 92, 78, 88],
    '英语': [90, 88, 95, 82],
    '物理': [78, 85, 88, 92]
})

# 列选择
df['数学']              # 单列 → Series
df[['数学', '英语']]    # 多列 → DataFrame
df.数学                 # 属性方式（列名无空格时）

# 行选择
df.iloc[0]              # 按位置（第1行）
df.iloc[1:3]           # 按位置（切片）
df.loc['row_name']     # 按标签
df.loc[0:2]            # 按标签（注意包含2）

# 条件筛选（最常用！）
df[df['数学'] > 85]                    # 数学 > 85 的行
df[(df['数学'] > 85) & (df['英语'] > 90)]  # AND
df[(df['数学'] > 90) | (df['英语'] > 95)]  # OR
df[df['姓名'].str.contains('张')]          # 字符串包含

# 复杂选择
df.query('数学 > 85 and 英语 > 88')  # query 方法（SQL 风格）
```

---

### 1.4 数据清洗（40分钟）

```python
# 创建有问题的 DataFrame
df = pd.DataFrame({
    '姓名': ['张三', '李四', None, '赵六', '张三'],
    '数学': [85, -1, 78, 88, 92],
    '英语': [90, 88, 95, None, 82],
    '日期': ['2024-01-01', '2024-01-02', '2024-01-03', None, '2024-01-05']
})

# 1. 缺失值处理
df.isnull()            # 返回布尔 DataFrame
df.notnull()           # 与上面相反
df.dropna()            # 删除有缺失值的行
df.fillna(df.mean())   # 用均值填充数值列
df['姓名'].fillna('未知', inplace=True)

# 2. 重复值处理
df.duplicated()        # 返回布尔 Series
df.drop_duplicates()   # 删除重复行

# 3. 数据类型转换
df['日期'] = pd.to_datetime(df['日期'])
df['数学'] = pd.to_numeric(df['数学'], errors='coerce')  # 无法转换变 NaN

# 4. 异常值处理
df['数学'] = df['数学'].replace(-1, np.nan)  # -1 替换为缺失
df['数学'] = df['数学'].clip(lower=0, upper=150)  # 限制范围

# 5. 字符串处理
df['姓名'].str.upper()        # 转大写
df['姓名'].str.strip()       # 去除空格
df['姓名'].str.contains('张') # 包含判断
df['姓名'].str.replace('张', '王')  # 替换

# 6. 排序
df.sort_values('数学', ascending=False)    # 按某列排序
df.sort_index()                           # 按索引排序

# 7. 重命名列
df.rename(columns={'姓名': 'Name', '数学': 'Math'}, inplace=True)
```

---

### 1.5 分组聚合（30分钟）

```python
# 模拟成绩数据
df = pd.DataFrame({
    '班级': ['A', 'A', 'B', 'B', 'A', 'B'],
    '姓名': ['张三', '李四', '王五', '赵六', '小明', '小红'],
    '数学': [85, 92, 78, 88, 76, 95],
    '英语': [90, 88, 95, 82, 78, 89]
})

# 基础聚合
df['数学'].mean()    # 平均值
df['数学'].sum()     # 总和
df['数学'].max()     # 最大
df['数学'].min()     # 最小
df['数学'].std()     # 标准差
df['数学'].count()   # 非空数量
df['数学'].nunique() # 唯一值数量

# 分组聚合（重要！）
df.groupby('班级').mean()                    # 按班级分组求均值
df.groupby('班级')[['数学', '英语']].mean()  # 指定列

# 多指标聚合
df.groupby('班级').agg({
    '数学': ['mean', 'max', 'min'],
    '英语': ['mean', 'std']
})

# 分组后迭代
for name, group in df.groupby('班级'):
    print(f"班级 {name}:")
    print(group)

# 透视表（类似 Excel 数据透视）
pd.pivot_table(df, values='数学', index='班级', aggfunc='mean')
```

---

### 1.6 数据合并（20分钟）

```python
# concat：沿轴拼接
df1 = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
df2 = pd.DataFrame({'A': [5, 6], 'B': [7, 8]})
pd.concat([df1, df2])          # 垂直拼接
pd.concat([df1, df2], axis=1) # 水平拼接

# merge：按列合并（类似 SQL JOIN）
students = pd.DataFrame({'学号': [1, 2, 3], '姓名': ['张三', '李四', '王五']})
scores = pd.DataFrame({'学号': [1, 2, 3], '数学': [85, 92, 78]})

# 内连接（默认）
pd.merge(students, scores, on='学号')

# 外连接（保留所有）
pd.merge(students, scores, on='学号', how='outer')

# 左连接
pd.merge(students, scores, on='学号', how='left')
```

---

### 1.7 数据可视化（20分钟）

```python
import matplotlib.pyplot as plt

# Pandas 内置绘图（基于 matplotlib）
df = pd.DataFrame({
    '月份': ['1月', '2月', '3月', '4月', '5月'],
    '销售额': [120, 135, 142, 158, 175],
    '成本': [80, 88, 92, 98, 105]
})

# 折线图
df.plot(x='月份', y='销售额', kind='line')
df.plot(x='月份', y=['销售额', '成本'], kind='line')  # 多列

# 柱状图
df.plot(x='月份', y='销售额', kind='bar')

# 饼图
df.plot(y='销售额', kind='pie', labels=df['月份'])

# 散点图
df.plot(x='销售额', y='成本', kind='scatter')

# 直方图
df['销售额'].plot(kind='hist', bins=10)

plt.tight_layout()
plt.show()
```

---

## 二、课堂练习

### 练习 1：Titanic 数据探索
```python
# Kaggle 经典入门数据集
# 下载：https://www.kaggle.com/competitions/titanic/data

import pandas as pd

# 读取数据
df = pd.read_csv('titanic.csv')

# 基础探索
print(df.shape)           # 数据维度
print(df.head())          # 前5行
print(df.info())         # 数据概览
print(df.describe())     # 数值统计

# 缺失值检查
print(df.isnull().sum())  # 每列缺失数量

# 分析生存率
print(df['Survived'].mean())  # 总体生存率

# 按性别统计生存率
print(df.groupby('Sex')['Survived'].mean())

# 按舱位统计
print(df.groupby('Pclass')['Survived'].mean())

# 绘制生存率柱状图
df.groupby('Sex')['Survived'].mean().plot(kind='bar')
```

### 练习 2：数据清洗实战
```python
# 给定脏数据
df = pd.DataFrame({
    'name': [' alice', 'Bob', 'CHARLIE', 'david'],
    'age': [25, -5, 30, 150],
    'email': ['alice@example.com', None, 'charlie@test.com', 'david@test.com'],
    'score': ['A', 'B', 'C', None]
})

# 清洗任务：
# 1. 名字首字母大写
# 2. 年龄异常值（<0 或 >120）替换为 NaN
# 3. 邮箱缺失值填充为 'unknown@test.com'
# 4. 分数填充为 'Unknown'
# 5. 删除 score 列有缺失的行
```

### 练习 3：房价数据聚合
```python
# 模拟房产数据
df = pd.DataFrame({
    '区域': ['朝阳', '海淀', '朝阳', '海淀', '西城', '朝阳', '西城'],
    '户型': ['2室1厅', '3室2厅', '1室0厅', '2室1厅', '3室1厅', '2室2厅', '1室0厅'],
    '面积': [85, 120, 45, 95, 110, 100, 50],
    '价格': [500, 850, 280, 680, 750, 620, 350]  # 万
})

# 计算：
# 1. 各区域的平均房价（万元/平米）
# 2. 各户型的最高/最低价格
# 3. 各区域的价格箱线图
```

---

## 三、常见错误速查

| 错误 | 原因 | 解决 |
|------|------|------|
| SettingWithCopyWarning | 链式索引产生副本 | 用 `.loc[...]` 而非 `[...][...]` |
| KeyError | 列名不存在 | 检查列名拼写，或用 `df.columns` 查看 |
| ValueError: cannot merge | 列类型不匹配 | 检查 dtype，用 `astype()` 转换 |
| MemoryError | 数据太大 | 用 `dtype` 降低精度，或分块读取 |

```python
# 降低内存
df = pd.read_csv('big_data.csv', dtype={'col1': 'float32', 'col2': 'int16'})
```

---

## 四、下一课预告

**第7课：机器学习概述**

- 监督 / 无监督 / 强化学习
- 训练集 / 测试集划分
- 过拟合与欠拟合
- 偏差-方差权衡

---

_整理：小爪 🐾_
