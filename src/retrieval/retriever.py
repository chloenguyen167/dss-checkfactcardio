"""RAG Retrieval: embedding claim (tiếng Việt) -> tìm top-K evidence trong FAISS.

Index và metadata được build trước bằng scripts/build_index.py.
Similarity = inner product trên vector đã normalize (cosine).
Query phải tách từ bằng ViTokenizer y hệt lúc build index (bi-encoder PhoBERT).
"""
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class Evidence:
    text: str
    source: str          # tên nguồn (Healthline, PubMed...)
    url: str
    retrieval_score: float


class Retriever:
    def __init__(self, cfg: dict):
        rcfg = cfg["retrieval"]
        self.model_name = rcfg["embedding_model"]
        self.index_path = ROOT / rcfg["index_path"]
        self.metadata_path = ROOT / rcfg["metadata_path"]
        self.top_k = rcfg.get("top_k", 8)
        self.min_score = rcfg.get("min_score", 0.0)
        self._model = None
        self._index = None
        self._meta = None

        # HyDE (query-time): dựng lười khi bật trong config.
        self._hyde = None
        if cfg.get("hyde", {}).get("enabled"):
            from ..llm import AzureChat
            from .hyde import HyDE
            self._hyde = HyDE(cfg, AzureChat(cfg))

    def _load(self):
        if self._model is not None:
            return
        import faiss
        from pyvi import ViTokenizer
        from sentence_transformers import SentenceTransformer

        self._segment = ViTokenizer.tokenize
        self._model = SentenceTransformer(self.model_name)
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Chưa có index tại {self.index_path}. "
                "Chạy: python scripts/build_index.py"
            )
        self._index = faiss.read_index(str(self.index_path))
        self._meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def retrieve(self, claim_vi: str, top_k: int | None = None) -> list[Evidence]:
        self._load()
        k = top_k or self.top_k
        # HyDE: embed đoạn giả định thay vì claim thô (fallback = claim gốc).
        query = self._hyde.generate(claim_vi) if self._hyde else claim_vi
        emb = self._model.encode([self._segment(query)], normalize_embeddings=True)
        scores, idx = self._index.search(emb.astype("float32"), k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            if i < 0 or score < self.min_score:
                continue
            doc = self._meta[i]
            results.append(Evidence(
                text=doc["text"], source=doc.get("source", "unknown"),
                url=doc.get("url", ""), retrieval_score=float(score),
            ))
        return results
