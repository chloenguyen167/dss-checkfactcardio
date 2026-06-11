"""Build FAISS index từ data/corpus/corpus.jsonl.

Usage: python scripts/build_index.py
Thêm evidence mới: append dòng JSON {"text", "source", "url"} vào corpus.jsonl
rồi chạy lại script này.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import load_config


def main():
    cfg = load_config()["retrieval"]
    corpus_path = ROOT / "data" / "corpus" / "corpus.jsonl"
    docs = [json.loads(line) for line in
            corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Corpus: {len(docs)} documents")

    model = SentenceTransformer(cfg["embedding_model"])
    emb = model.encode([d["text"] for d in docs],
                       normalize_embeddings=True, show_progress_bar=True)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.asarray(emb, dtype="float32"))

    index_path = ROOT / cfg["index_path"]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    (ROOT / cfg["metadata_path"]).write_text(
        json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Saved index -> {index_path}")


if __name__ == "__main__":
    main()
