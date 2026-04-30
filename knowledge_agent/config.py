import os
# OpenAI 兼容接口配置
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your_api_key")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
# 向量库与文档目录
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "faiss_index")
DOCS_PATH = os.getenv("DOCS_PATH", "sample_docs")
# 文本切分参数
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
# 检索参数
TOP_K = int(os.getenv("TOP_K", 3))
# 低置信度阈值（简单示例）
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", 0.35))
