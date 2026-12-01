from app.rag.retrieval import vector_search, bm25_search
from app.rag.reranker import hybrid_rerank


def test_retrieval_pipeline():

    query = "如何利用文本向量进行语义检索？"
    top_k = 3

    print("\n========== 1. 向量检索测试 ==========")

    vector_results = vector_search(query, top_k=top_k)

    assert len(vector_results) > 0, "向量检索没有返回结果！"

    for result in vector_results:
        print("ID：", result["id"])
        print("文本：", result["document"])


    print("\n========== 2. BM25 检索测试 ==========")

    bm25_results = bm25_search(query, top_k=top_k)

    assert len(bm25_results) > 0, "BM25 检索没有返回结果！"

    for result in bm25_results:
        print("ID：", result["id"])
        print("文本：", result["document"])


    print("\n========== 3. 融合排序测试 ==========")

    final_results = hybrid_rerank(query, top_k=top_k)

    assert len(final_results) > 0, "融合排序没有返回结果！"

    scores = [
        result["rerank_score"]
        for result in final_results
    ]

    assert scores == sorted(scores, reverse=True), "排序结果不正确！"

    ids = [result["id"] for result in final_results]

    assert len(ids) == len(set(ids)), "融合结果存在重复文档！"

    for index, result in enumerate(final_results, start=1):
        print(f"\n排名：{index}")
        print("ID：", result["id"])
        print("文本：", result["document"])
        print("相关性分数：", result["rerank_score"])


    print("\n========== 测试结果 ==========")
    print("向量检索：通过")
    print("BM25 检索：通过")
    print("融合排序：通过")
    print("去重检查：通过")
    print("召回链路测试全部通过！")


if __name__ == "__main__":
    test_retrieval_pipeline()