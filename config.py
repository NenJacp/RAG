import os

class Config:
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11435")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "128"))

    TOP_K = int(os.getenv("TOP_K", "5"))

    SIMILARITY_METRIC = os.getenv("SIMILARITY_METRIC", "cosine")

    SIMILARITY_METRICS = ["cosine", "euclidean", "dot"]

    RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() == "true"
    RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))

    ENABLE_METRICS = os.getenv("ENABLE_METRICS", "false").lower() == "true"

    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_knowledge_base")

config = Config()
