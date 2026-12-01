from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from app.core.config import settings


# =====================================
# 1. 初始化 DeepSeek
# =====================================

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=settings.DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
    temperature=0
)


# =====================================
# 2. 设计 RAG Prompt 模板
# =====================================

rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
你是一个专业的知识问答助手。

请严格根据下面提供的参考资料回答用户问题。

要求：
1. 只能依据参考资料回答。
2. 不要编造参考资料中没有的信息。
3. 如果参考资料无法回答问题，请明确说明。
4. 回答中的每个重要事实都必须标注来源。
5. 引用格式必须为 [文档ID]。
6. 只能引用实际提供的文档ID。

参考资料：

{context}

用户问题：

{question}

请给出回答：
"""
)


# =====================================
# 3. 构建带来源的 Prompt
# =====================================

def build_rag_prompt(query: str, retrieved_docs: list) -> str:

    context = ""

    for doc in retrieved_docs:
        context += (
            f"\n文档ID：{doc['id']}\n"
            f"文档内容：{doc['document']}\n"
        )

    return rag_prompt.format(
        context=context,
        question=query
    )


# =====================================
# 4. 普通调用 DeepSeek
# =====================================

def generate_answer(prompt: str):

    response = llm.invoke(prompt)

    return response.content


# =====================================
# 5. 流式调用 DeepSeek
# =====================================

async def generate_answer_stream(prompt: str):

    async for chunk in llm.astream(prompt):

        content = chunk.content

        if isinstance(content, str) and content:
            yield content


# =====================================
# 6. 验证 Prompt 和来源引用
# =====================================

if __name__ == "__main__":

    retrieved_docs = [
        {
            "id": "doc_001",
            "document": "RAG 是检索增强生成技术。它通过检索外部知识库中的相关资料，为大语言模型提供额外的参考信息。"
        },
        {
            "id": "doc_002",
            "document": "RAG 可以帮助大语言模型减少幻觉，并提高回答的准确性。"
        }
    ]

    query = "什么是 RAG？它有什么作用？"

    prompt = build_rag_prompt(query, retrieved_docs)

    print("========== 构建的 Prompt ==========")
    print(prompt)

    answer = generate_answer(prompt)

    print("\n========== DeepSeek 最终回答 ==========")
    print(answer)