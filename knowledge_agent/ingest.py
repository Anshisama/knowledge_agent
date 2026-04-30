from rag_engine import load_documents, build_index
from config import DOCS_PATH
if __name__ == "__main__":
    docs = load_documents(DOCS_PATH)
    print(f"加载文档块数量: {len(docs)}")
    build_index(docs)
    print("向量索引构建完成。")
