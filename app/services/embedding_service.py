from sentence_transformers import SentenceTransformer


# 加载中文 Embedding 模型
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

model = SentenceTransformer(MODEL_NAME)


def get_embeddings(texts):
    """
    将文本转换成向量
    """
    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


if __name__ == "__main__":

    test_texts = [
        "RAG 是一种检索增强生成技术。",
        "ChromaDB 是一个向量数据库。",
        "今天天气非常好。"
    ]

    vectors = get_embeddings(test_texts)

    print("Embedding 测试成功！")
    print("文本数量：", len(test_texts))
    print("向量维度：", len(vectors[0]))
    print("第一段文本的向量：")
    print(vectors[0])