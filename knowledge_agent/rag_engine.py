import os
import glob
from typing import List, Dict, Any
import faiss
import numpy as np
from openai import OpenAI
from config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    VECTOR_STORE_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    LOW_CONFIDENCE_THRESHOLD,
)
client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)
def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
def get_embedding(text: str) -> List[float]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding
def load_documents(docs_path: str) -> List[Dict[str, Any]]:
    docs = []
    for file_path in glob.glob(os.path.join(docs_path, "*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        chunks = split_text(content)
        for idx, chunk in enumerate(chunks):
            docs.append({
                "source": os.path.basename(file_path),
                "chunk_id": idx,
                "text": chunk
            })
    return docs
def build_index(docs: List[Dict[str, Any]]):
    if not docs:
        raise ValueError("没有可索引的文档，请检查 sample_docs 目录。")
    embeddings = []
    for doc in docs:
        emb = get_embedding(doc["text"])
        embeddings.append(emb)
    embeddings_np = np.array(embeddings).astype("float32")
    dim = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings_np)
    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    faiss.write_index(index, os.path.join(VECTOR_STORE_PATH, "docs.index"))
    np.save(os.path.join(VECTOR_STORE_PATH, "docs.npy"), embeddings_np)
    import json
    with open(os.path.join(VECTOR_STORE_PATH, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
def load_index():
    import json
    index_path = os.path.join(VECTOR_STORE_PATH, "docs.index")
    metadata_path = os.path.join(VECTOR_STORE_PATH, "metadata.json")
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        raise FileNotFoundError("向量索引不存在，请先执行 ingest.py")
    index = faiss.read_index(index_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata
def retrieve(query: str, top_k: int = TOP_K):
    index, metadata = load_index()
    query_emb = np.array([get_embedding(query)]).astype("float32")
    distances, indices = index.search(query_emb, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        score = 1 / (1 + float(dist))  # 简单转成相似度分数
        item = metadata[idx].copy()
        item["score"] = score
        results.append(item)
    return results
def generate_answer(query: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not retrieved_docs:
        return {
            "answer": "未检索到相关知识，建议转人工处理。",
            "sources": [],
            "confidence": 0.0,
            "need_human": True
        }
    context = "\n\n".join([
        f"[来源: {doc['source']} - chunk {doc['chunk_id']}]\n{doc['text']}"
        for doc in retrieved_docs
    ])
    prompt = f"""
你是企业内部知识库问答助手。请严格基于提供的知识片段回答问题，不要编造。
如果知识片段不足以回答，请明确说“根据现有知识无法确认，建议转人工”。
用户问题：
{query}
知识片段：
{context}
请输出：
1. 简洁准确的答案
2. 如无法确认，请直接说明
"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的企业知识库问答助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    answer = response.choices[0].message.content.strip()
    confidence = sum(doc["score"] for doc in retrieved_docs) / len(retrieved_docs)
    need_human = confidence < LOW_CONFIDENCE_THRESHOLD or "建议转人工" in answer or "无法确认" in answer
    sources = [
        {
            "source": doc["source"],
            "chunk_id": doc["chunk_id"],
            "score": round(doc["score"], 4),
            "text": doc["text"][:200]
        }
        for doc in retrieved_docs
    ]
    return {
        "answer": answer,
        "sources": sources,
        "confidence": round(confidence, 4),
        "need_human": need_human
    }
