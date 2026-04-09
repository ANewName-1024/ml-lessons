# P4-03：LangChain 快速上手

> **时长**：60分钟  
> **目标**：掌握 LangChain 核心概念

---

## 一、LangChain 组件（15分钟）

```
LangChain = LLM + Prompt + Memory + Tools + Chain
```

---

## 二、快速示例（20分钟）

```python
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-3.5-turbo")

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的{language}老师"),
    ("user", "{question}")
])

chain = prompt | llm

response = chain.invoke({
    "language": "数学",
    "question": "什么是勾股定理？"
})
print(response.content)
```

---

## 三、Memory（15分钟）

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()

memory.save_context({"input": "我叫小明"}, {"output": "你好小明！"})
memory.save_context({"input": "今天天气怎么样？"}, {"output": "今天天气晴朗！"})

print(memory.load_memory_variables({}))
```

---

## 四、Tools（10分钟）

```python
from langchain.agents import initialize_agent, load_tools

tools = load_tools(["serpapi", "llm-math"], llm=llm)
agent = initialize_agent(tools, llm, agent="zero-shot-react-description")
agent.run("今天北京的天气怎么样？")
```

---

## 五、检查清单

```
□ LangChain 组件：LLM + Prompt + Chain + Memory + Tools
□ prompt | llm 管道方式
□ 对话记忆 ConversationBufferMemory
□ Agent 调用工具搜索/计算
```

---

## 六、下一课预告

**P4-04：RAG 检索增强生成实战**

---

_整理：小爪 🐾_
