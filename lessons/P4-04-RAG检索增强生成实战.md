# P4-04：RAG 检索增强生成实战

> **时长**：90分钟  
> **目标**：掌握 RAG 完整流程

---

## 一、RAG 原理（15分钟）

```
RAG = Retrieval + Augmented + Generation

用户问题 → 检索相关文档 → 拼接进 Prompt → LLM 生成回答
```

---

## 二、文档加载与分割（20分钟）

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 加载文档
loader = TextLoader("document.txt")
documents = loader.load()

# 分割文本
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"分割成 {len(chunks)} 个片段")
```

---

## 三、向量数据库（30分钟）

```python
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings

# 存入向量数据库
embeddings = OpenAIEmbeddings()
db = Chroma.from_documents(chunks, embeddings, persist_directory="db")

# 检索
query = "什么是人工智能？"
docs = db.similarity_search(query, k=3)
print(f"检索到 {len(docs)} 个相关片段")
for doc in docs:
    print(f"- {doc.page_content[:100]}...")
```

---

## 四、完整 RAG 链（25分钟）

```python
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model="gpt-3.5-turbo")
retriever = db.as_retriever()
chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

question = "人工智能的定义是什么？"
answer = chain.run(question)
print(answer)
```

---

## 五、检查清单

```
□ 文档加载 TextLoader
□ 文本分割 RecursiveCharacterTextSplitter
□ 向量存储 Chroma
□ 检索 + 生成 RetrievalQA
```

---

## 六、下一课预告

**P4-05：Agent 构建与工具调用**

---

_整理：小爪 🐾_
