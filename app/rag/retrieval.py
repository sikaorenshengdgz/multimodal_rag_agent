import jieba
from rank_bm25 import BM25Okapi

from app.chroma_db import collection
from app.rag.data_prepare import get_prepared_data
from app.services.embedding_service import get_embeddings


# 获取已有的文本数据
documents, ids, metadatas = get_prepared_data()


# ==============================
# 1. 向量检索
# ==============================

def vector_search(query, top_k=3):

    # 将查询文本转换成向量
    query_embedding = get_embeddings([query])

    # 使用 ChromaDB 进行相似度检索
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    search_results = []

    for i in range(len(results["ids"][0])):
        search_results.append({
            "id": results["ids"][0][i],
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": results["distances"][0][i]
        })

    return search_results


# ==============================
# 2. BM25 检索
# ==============================

# 对所有文本进行中文分词
tokenized_documents = [
    list(jieba.cut(doc))
    for doc in documents
]

# 创建 BM25 检索器
bm25 = BM25Okapi(tokenized_documents)


def bm25_search(query, top_k=3):

    # 对查询文本进行分词
    tokenized_query = list(jieba.cut(query))

    # 计算 BM25 分数
    scores = bm25.get_scores(tokenized_query)

    # 按照分数从高到低排序
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    search_results = []

    for i in ranked_indices[:top_k]:
        search_results.append({
            "id": ids[i],
            "document": documents[i],
            "metadata": metadatas[i],
            "score": float(scores[i])
        })

    return search_results


# ==============================
# 3. 双路召回测试
# ==============================

if __name__ == "__main__":

    query = "如何利用文本向量进行语义检索？"

    print("\n========== 向量检索结果 ==========")

    vector_results = vector_search(query)

    for result in vector_results:
        print("\nID：", result["id"])
        print("文本：", result["document"])
        print("距离：", result["score"])

    print("\n========== BM25 检索结果 ==========")

    bm25_results = bm25_search(query)

    for result in bm25_results:
        print("\nID：", result["id"])
        print("文本：", result["document"])
        print("BM25分数：", result["score"])