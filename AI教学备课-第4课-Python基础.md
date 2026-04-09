# 第4课：Python 基础（3小时）

> 课时：3小时  
> 教学目标：掌握 Python 基本语法，具备独立编写代码的能力

---

## 一、教学内容

### 1.1 环境准备（15分钟）

**检查 JupyterLab 是否正常：**
```bash
jupyter lab
```
浏览器打开 http://localhost:8888

**Python 版本：**
```python
import sys
print(sys.version)  # 应该是 3.14.x
```

---

### 1.2 变量与数据类型（30分钟）

```python
# 整数
x = 10
print(type(x))  # <class 'int'>

# 浮点数
pi = 3.14159
print(type(pi))  # <class 'float'>

# 字符串
name = "魏超"
print(type(name))  # <class 'str'>

# 布尔值
is_student = True
print(type(is_student))  # <class 'bool'>

# 多重赋值
a, b, c = 1, 2, 3
```

**类型转换：**
```python
int("42")      # 字符串转整数 → 42
float("3.14")  # 字符串转浮点 → 3.14
str(100)       # 整数转字符串 → "100"
bool(0)        # → False（0是False，其他是True）
bool(1)        # → True
```

---

### 1.3 字符串处理（30分钟）

```python
s = "Hello, World!"

# 基本操作
len(s)          # 长度：13
s[0]            # 第一个字符：'H'
s[-1]           # 最后一个字符：'!'
s[0:5]          # 切片：[0,5) → 'Hello'
s.upper()       # 大写：'HELLO, WORLD!'
s.lower()       # 小写：'hello, world!'
s.replace("World", "Python")  # 替换
s.split(",")    # 分割 → ['Hello', ' World!']
s.find("World") # 查找位置 → 7（找不到返回-1）
```

**字符串格式化（三种方式）：**
```python
name = "小明"
age = 20

# 方式1：f-string（推荐）
print(f"我叫{name}，今年{age}岁")

# 方式2：format
print("我叫{}，今年{}岁".format(name, age))

# 方式3：%
print("我叫%s，今年%d岁" % (name, age))
```

**练习：**
```python
# 从邮箱提取用户名
email = "weichao@example.com"
username = email.split("@")[0]
print(username)  # weichao
```

---

### 1.4 条件判断（20分钟）

```python
score = 85

if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"  # 走这里
elif score >= 70:
    grade = "C"
else:
    grade = "D"

print(f"成绩等级: {grade}")  # B
```

**三元表达式：**
```python
result = "通过" if score >= 60 else "不通过"
```

---

### 1.5 循环（30分钟）

**for 循环：**
```python
# 遍历列表
fruits = ["苹果", "香蕉", "橙子"]
for fruit in fruits:
    print(fruit)

# 遍历数字
for i in range(5):      # 0, 1, 2, 3, 4
    print(i)

for i in range(1, 10, 2):  # 1, 3, 5, 7, 9（步长2）
    print(i)

# enumerate：同时获取索引和值
for i, fruit in enumerate(fruits):
    print(f"{i}: {fruit}")
```

**while 循环：**
```python
count = 0
while count < 5:
    print(count)
    count += 1
```

**break / continue：**
```python
for i in range(10):
    if i == 3:
        continue  # 跳过3
    if i == 7:
        break     # 提前退出
    print(i)
# 输出：0, 1, 2, 4, 5, 6
```

---

### 1.6 列表（List）（30分钟）

```python
# 创建
nums = [1, 2, 3, 4, 5]
mixed = [1, "hello", 3.14, True]

# 常用操作
nums.append(6)      # 末尾添加
nums.insert(0, 0)   # 指定位置插入
nums.pop()          # 末尾删除
nums.pop(2)         # 删除索引2的元素
nums.remove(3)      # 删除第一个3
nums.sort()         # 排序
nums.reverse()      # 反转
len(nums)           # 长度
nums[2:4]           # 切片
```

**列表推导式（重要！）：**
```python
# 传统写法
squares = []
for i in range(10):
    squares.append(i**2)

# 列表推导式（Pythonic）
squares = [i**2 for i in range(10)]

# 带条件
even_squares = [i**2 for i in range(10) if i % 2 == 0]
# [0, 4, 16, 36, 64]

# 二维列表
matrix = [[i*j for j in range(3)] for i in range(3)]
# [[0,0,0], [0,1,2], [0,2,4]]
```

---

### 1.7 字典（Dict）（20分钟）

```python
# 创建
person = {
    "name": "小明",
    "age": 25,
    "city": "北京"
}

# 访问
print(person["name"])      # 小明
print(person.get("job", "未知"))  # 未知（不存在时用默认值）

# 修改
person["age"] = 26
person["job"] = "工程师"   # 添加新键值对

# 遍历
for key in person:
    print(f"{key}: {person[key]}")

for key, value in person.items():
    print(f"{key}: {value}")
```

---

### 1.8 函数（30分钟）

```python
# 基本定义
def greet(name):
    return f"你好, {name}!"

print(greet("小明"))  # 你好, 小明!

# 默认参数
def power(base, exponent=2):
    return base ** exponent

print(power(3))     # 9（默认平方）
print(power(3, 3))  # 27（立方）

# 多返回值
def min_max(numbers):
    return min(numbers), max(numbers)

low, high = min_max([1, 5, 3, 9, 2])
print(f"最小: {low}, 最大: {high}")

# 变量参数 *args
def sum_all(*args):
    return sum(args)

print(sum_all(1, 2, 3, 4, 5))  # 15

# 关键字参数 **kwargs
def print_info(**kwargs):
    for key, value in kwargs.items():
        print(f"{key}: {value}")

print_info(name="小明", age=25, city="北京")
```

**Lambda 函数（匿名函数）：**
```python
# 普通函数
def square(x):
    return x**2

# Lambda 版本
square = lambda x: x**2

# 配合 map / filter
nums = [1, 2, 3, 4, 5]
squares = list(map(lambda x: x**2, nums))  # [1, 4, 9, 16, 25]
evens = list(filter(lambda x: x % 2 == 0, nums))  # [2, 4]
```

---

### 1.9 文件读写（15分钟）

```python
# 写入
with open("test.txt", "w", encoding="utf-8") as f:
    f.write("第一行\n")
    f.write("第二行\n")

# 读取
with open("test.txt", "r", encoding="utf-8") as f:
    content = f.read()        # 全部读取
    # 或者
    lines = f.readlines()     # 按行读取成列表

# 追加
with open("test.txt", "a", encoding="utf-8") as f:
    f.write("追加一行\n")
```

---

## 二、课后练习

### 练习 1：温度转换
```python
# 写一个函数，将摄氏度和华氏度互相转换
# 公式：C = (F-32) * 5/9
#       F = C * 9/5 + 32
```

### 练习 2：判断质数
```python
# 写一个函数判断一个数是否是质数
# 质数：只能被1和自身整除的大于1的整数
def is_prime(n):
    # 你的代码
    pass
```

### 练习 3：斐波那契数列
```python
# 打印前20个斐波那契数
# 1, 1, 2, 3, 5, 8, 13, ...
```

### 练习 4：词频统计
```python
# 统计一段文字中每个单词出现的次数
text = "the quick brown fox jumps over the lazy dog the fox"
# 输出类似：{'the': 2, 'quick': 1, 'brown': 1, ...}
```

### 练习 5：九宫格乘法表
```python
# 打印九九乘法表（对齐格式）
# 1x1=1
# 1x2=2  2x2=4
# ...
```

---

## 三、答案参考

### 练习 1
```python
def celsius_to_fahrenheit(c):
    return c * 9/5 + 32

def fahrenheit_to_celsius(f):
    return (f - 32) * 5/9

print(celsius_to_fahrenheit(0))    # 32.0
print(fahrenheit_to_celsius(100))  # 37.777...
```

### 练习 2
```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True

print([x for x in range(20) if is_prime(x)])
# [2, 3, 5, 7, 11, 13, 17, 19]
```

### 练习 4
```python
from collections import Counter

text = "the quick brown fox jumps over the lazy dog the fox"
words = text.split()
counter = Counter(words)
print(counter)
```

---

## 四、环境问题排查

| 问题 | 解决 |
|------|------|
| JupyterLab 闪退 | 用 `jupyter lab --no-browser` 启动，看错误信息 |
| 中文显示乱码 | 文件开头加 `# -*- coding: utf-8 -*-` |
| 导入报错 No module | `pip install 模块名` |
| 中途想清空变量 | `reset` 或 `kernel restart` |

---

## 五、下一课预告

**第5课：NumPy 数值计算**

- 数组创建
- 向量运算
- 矩阵运算
- 广播机制
- 常用函数

---

_整理：小爪 🐾_
