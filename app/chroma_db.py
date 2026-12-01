import chromadb

# 1. 创建持久化数据库客户端
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 2. 创建 Collection
collection = client.get_or_create_collection(
    name="rag_documents",
    metadata={"description": "RAG 文档向量集合"}
)

print("ChromaDB 初始化成功！")
print("Collection 名称：", collection.name)
