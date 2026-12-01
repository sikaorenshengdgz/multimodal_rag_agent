from app.chroma_db import collection
from app.rag.data_prepare import get_prepared_data
from app.services.embedding_service import get_embeddings


def build_vector_index():

    # 1. 获取准备好的文本、ID 和元数据
    documents, ids, metadatas = get_prepared_data()

    # 2. 使用 BGE 模型生成文本向量
    embeddings = get_embeddings(documents)

    # 3. 将文本、向量和元数据存入 ChromaDB
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("向量索引构建成功！")
    print("写入文本数量：", len(documents))
print("数据库中的数据数量：", collection.count())

if __name__ == "__main__":
    build_vector_index()