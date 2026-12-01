import jieba
from rank_bm25 import BM25Okapi
from FlagEmbedding import FlagReranker
from functools import lru_cache

from app.chroma_db import collection
from app.rag.data_prepare import get_prepared_data
from app.services.embedding_service import get_embeddings


# =====================================
# 1. 准备数据
# =====================================

documents, ids, metadatas = get_prepared_data()

tokenized_documents = [
    list(jieba.cut(doc))
    for doc in documents
]

bm25 = BM25Okapi(tokenized_documents)


# =====================================
# 2. 延迟加载 Reranker 模型
# =====================================

@lru_cache(maxsize=1)
def get_reranker():
    print("正在加载 BGE-Reranker 模型...")

    model = FlagReranker(
        "BAAI/bge-reranker-base",
        use_fp16=False
    )

    print("BGE-Reranker 模型加载成功！")

    return model


# =====================================
# 3. 向量检索
# =====================================

def vector_search(query, top_k=5):
    query_embedding = get_embeddings([query])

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


# =====================================
# 4. BM25 关键词检索
# =====================================

def bm25_search(query, top_k=5):
    tokenized_query = list(jieba.cut(query))

    scores = bm25.get_scores(tokenized_query)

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


# =====================================
# 5. 混合检索
# =====================================

def hybrid_retrieval(query, top_k=3):
    vector_results = vector_search(query, top_k=5)

    bm25_results = bm25_search(query, top_k=5)

    merged_results = {}

    for result in vector_results + bm25_results:
        if result["id"] not in merged_results:
            merged_results[result["id"]] = result

    return list(merged_results.values())[:top_k]


# =====================================
# 6. BGE 重排序
# =====================================

def hybrid_rerank(query, top_k=3):
    candidates = hybrid_retrieval(query, top_k=5)

    if not candidates:
        return []

    # 只有真正执行重排序时才加载模型
    reranker = get_reranker()

    sentence_pairs = [
        [query, result["document"]]
        for result in candidates
    ]

    scores = reranker.compute_score(
        sentence_pairs,
        normalize=True
    )

    if isinstance(scores, float):
        scores = [scores]

    for result, score in zip(candidates, scores):
        result["rerank_score"] = float(score)

    candidates.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return candidates[:top_k]


# =====================================
# 7. Precision@1
# =====================================

def precision_at_1(results, relevant_ids):
    if not results:
        return 0

    return int(results[0]["id"] in relevant_ids)


# =====================================
# 8. MRR
# =====================================

def reciprocal_rank(results, relevant_ids):
    for rank, result in enumerate(results, start=1):
        if result["id"] in relevant_ids:
            return 1 / rank

    return 0


# =====================================
# 9. Reranker 效果对比
# =====================================

def run_comparison():

    test_cases = [
        {
            "query": "如何利用文本向量进行语义检索？",
            "relevant_ids": {
                "doc_002", "doc_003", "doc_007", "doc_010"
            }
        },
        {
            "query": "RAG 如何结合外部知识库和大语言模型？",
            "relevant_ids": {"doc_001", "doc_008"}
        },
        {
            "query": "BM25 如何实现关键词检索？",
            "relevant_ids": {"doc_004"}
        },
        {
            "query": "BGE-Reranker 有什么作用？",
            "relevant_ids": {"doc_005"}
        },
        {
            "query": "Python 主要应用在哪些领域？",
            "relevant_ids": {"doc_006"}
        }
    ]

    before_p1 = []
    after_p1 = []

    before_mrr = []
    after_mrr = []

    for case in test_cases:

        query = case["query"]
        relevant_ids = case["relevant_ids"]

        before_results = hybrid_retrieval(query, top_k=3)
        after_results = hybrid_rerank(query, top_k=3)

        p1_before = precision_at_1(before_results, relevant_ids)
        p1_after = precision_at_1(after_results, relevant_ids)

        mrr_before = reciprocal_rank(before_results, relevant_ids)
        mrr_after = reciprocal_rank(after_results, relevant_ids)

        before_p1.append(p1_before)
        after_p1.append(p1_after)

        before_mrr.append(mrr_before)
        after_mrr.append(mrr_after)

        print("\n" + "=" * 50)
        print("查询：", query)

        print("\n========== 无 Rerank ==========")

        for rank, result in enumerate(before_results, start=1):
            print(f"排名 {rank}：{result['id']} | {result['document']}")

        print("\n========== 有 Rerank ==========")

        for rank, result in enumerate(after_results, start=1):
            print(
                f"排名 {rank}：{result['id']} | "
                f"Rerank 分数：{result['rerank_score']:.4f}"
            )

        print("\n========== 本组评价 ==========")

        print("无 Rerank Precision@1：", p1_before)
        print("有 Rerank Precision@1：", p1_after)

        print("无 Rerank MRR：", round(mrr_before, 4))
        print("有 Rerank MRR：", round(mrr_after, 4))

    print("\n" + "=" * 50)
    print("最终平均评价结果")

    avg_before_p1 = sum(before_p1) / len(before_p1)
    avg_after_p1 = sum(after_p1) / len(after_p1)

    avg_before_mrr = sum(before_mrr) / len(before_mrr)
    avg_after_mrr = sum(after_mrr) / len(after_mrr)

    print("\nPrecision@1：")
    print("无 Rerank：", round(avg_before_p1, 4))
    print("有 Rerank：", round(avg_after_p1, 4))

    print("\nMRR：")
    print("无 Rerank：", round(avg_before_mrr, 4))
    print("有 Rerank：", round(avg_after_mrr, 4))

    print("\n========== 实验结论 ==========")

    if avg_after_mrr > avg_before_mrr:
        print("Rerank 提高了整体检索排序效果。")

    elif avg_after_mrr < avg_before_mrr:
        print("Rerank 降低了当前测试集的整体排序效果。")

    else:
        print("Rerank 没有改变当前测试集的整体 MRR 表现。")


if __name__ == "__main__":
    run_comparison()