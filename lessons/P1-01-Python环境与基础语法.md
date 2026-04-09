# P1-01：Python 环境搭建与基础语法

> **时长**：45分钟  
> **目标**：能运行 Python 代码，理解基础语法

---

## 一、启动 JupyterLab（5分钟）

```bash
# 在终端输入
jupyter lab
```

浏览器打开 http://localhost:8888

**常用快捷键：**
```
Shift + Enter   运行当前单元格
Tab            代码补全
Esc            命令模式
A / B         在上方 / 下方插入单元格
DD            删除单元格
```

---

## 二、第一个程序（10分钟）

```python
# 我的第一个 Python 程序
print("Hello, World!")

# 注释：用 # 开头

# 变量
name = "小明"
age = 20

print(f"我叫{name}，今年{age}岁")

# 多重赋值
x, y, z = 1, 2, 3
```

---

## 三、数据类型（15分钟）

```python
# 整数
a = 10
print(type(a))  # <class 'int'>

# 浮点数
b = 3.14
print(type(b))  # <class 'float'>

# 字符串
c = "Hello"
print(type(c))  # <class 'str'>

# 布尔值
d = True
print(type(d))  # <class 'bool'>

# 类型转换
str(123)    # "123"
int("456")   # 456
float("7.89") # 7.89
bool(1)      # True
bool(0)      # False
```

---

## 四、字符串基础（15分钟）

```python
s = "Hello, Python!"

# 基本操作
len(s)           # 长度
s[0]            # 第一个字符：'H'
s[-1]           # 最后一个字符：'!'
s[0:5]          # 切片：[0,5)：'Hello'
s.upper()       # 大写
s.lower()       # 小写
s.replace("Python", "World")  # 替换

# 字符串拼接
name = "小明"
age = 20
message = f"我叫{name}，今年{age}岁"  # f-string（推荐）
print(message)
```

---

## 五、课堂练习（5分钟）

```python
# 练习1：自我介绍
print("大家好，我是小明")
print("我喜欢编程")

# 练习2：用 f-string 介绍自己
name = "你的名字"
hobby = "编程"
print(f"大家好，我叫{name}，我喜欢{hobby}")
```

---

## 六、检查清单

```
□ 会打开 JupyterLab
□ 能运行代码单元格
□ 知道 4 种基本数据类型（int/float/str/bool）
□ 会用 f-string 格式化字符串
```

---

## 七、下一课预告

**P1-02：数据类型、字符串、条件判断**
- 数值运算
- 字符串高级操作
- if/else 条件判断

---

_整理：小爪 🐾_
