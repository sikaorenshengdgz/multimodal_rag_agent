# 准备测试文本
documents = [
    "RAG 是一种结合信息检索和大语言模型生成能力的技术。",
    "Embedding 可以将文本转换成向量，用于计算文本之间的语义相似度。",
    "ChromaDB 是一个向量数据库，可以存储向量并进行相似度检索。",
    "BM25 是一种基于关键词匹配的经典文本检索算法，通过词频和逆文档频率计算文档相关性。",
    "BGE-Reranker 是一种文本重排序模型，可以计算查询与候选文档之间的相关性分数。",
    "Python 是一种广泛使用的编程语言，常用于人工智能、数据分析和自动化开发。",
    "向量数据库能够存储文本向量，并根据向量之间的距离或相似度检索相关数据。",
    "RAG 系统通过检索外部知识库中的相关资料，为大语言模型提供上下文信息。",
    "机器学习是人工智能的一个重要分支，通过数据训练模型，使模型能够识别规律并进行预测。",
    "余弦相似度是一种衡量两个向量方向相似程度的方法，常用于文本语义匹配。"
]

# 为每段文本分配唯一 ID
ids = [
    "doc_001",
    "doc_002",
    "doc_003",
    "doc_004",
    "doc_005",
    "doc_006",
    "doc_007",
    "doc_008",
    "doc_009",
    "doc_010"
]

# 准备每段文本的附加信息
metadatas = [
    {"category": "RAG", "source": "test"},
    {"category": "Embedding", "source": "test"},
    {"category": "ChromaDB", "source": "test"},
    {"category": "BM25", "source": "test"},
    {"category": "Reranker", "source": "test"},
    {"category": "Python", "source": "test"},
    {"category": "VectorDatabase", "source": "test"},
    {"category": "RAG", "source": "test"},
    {"category": "MachineLearning", "source": "test"},
    {"category": "Similarity", "source": "test"}
]


def get_prepared_data():
    return documents, ids, metadatas


if __name__ == "__main__":
    documents, ids, metadatas = get_prepared_data()

    print("数据准备成功！")
    print("文本数量：", len(documents))
    print("ID 数量：", len(ids))
    print("元数据数量：", len(metadatas))

    for i in range(len(documents)):
        print(f"\n编号：{ids[i]}")
        print(f"文本：{documents[i]}")
        print(f"元数据：{metadatas[i]}")