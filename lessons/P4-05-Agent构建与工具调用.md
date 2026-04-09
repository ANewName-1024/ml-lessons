# P4-05：Agent 构建与工具调用

> **时长**：90分钟  
> **目标**：构建能自主行动的 Agent

---

## 一、ReAct 范式（15分钟）

```
ReAct = Reasoning + Acting

Thought → Action → Observation → Thought → ...
（思考 → 行动 → 观察 → 循环）
```

---

## 二、定义工具（25分钟）

```python
from langchain.tools import Tool
import requests

def get_weather(city):
    """获取城市天气"""
    api_key = "YOUR_API_KEY"
    url = f"https://api.weather.com?city={city}&key={api_key}"
    return requests.get(url).json()

weather_tool = Tool(
    name="get_weather",
    func=get_weather,
    description="获取指定城市的当前天气"
)
```

---

## 三、构建 Agent（30分钟）

```python
from langchain.agents import initialize_agent, load_tools

llm = ChatOpenAI(model="gpt-4")

tools = load_tools(["serpapi", "llm-math"], llm=llm)
tools.append(weather_tool)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True  # 显示思考过程
)

result = agent.run("北京今天的天气怎么样？适合出门吗？")
print(result)
```

---

## 四、多 Agent 协作（20分钟）

```python
# Agent A：负责检索文档
retriever_agent = initialize_agent(retriever_tools, llm, ...)

# Agent B：负责生成回答
writer_agent = initialize_agent(writer_tools, llm, ...)

# A 先检索，B 再生成
context = retriever_agent.run(user_question)
final_answer = writer_agent.run(f"基于以下内容回答：{context}")
```

---

## 五、检查清单

```
□ ReAct = 思考 + 行动 + 观察循环
□ Tool = name + func + description
□ initialize_agent 初始化
□ verbose=True 显示推理过程
```

---

## 六、下一课预告

**P4-06：模型部署与服务化**

---

_整理：小爪 🐾_
