"""Build FAISS index từ corpus tiếng Việt (config `corpus.sources`).

Pipeline build:
  đọc nguồn (csv/jsonl) -> cắt chunk câu chồng lấp -> [lọc tim mạch?]
  -> [contextual retrieval: LLM sinh ngữ cảnh cho mỗi chunk] -> prepend
  -> tách từ ViTokenizer -> embed bi-encoder tiếng Việt -> FAISS + metadata.

Metadata lưu text THÔ (chưa tách từ, không kèm ngữ cảnh) để NLI + hiển thị;
bản (ngữ cảnh + chunk) đã tách từ chỉ dùng để encode.

Contextual retrieval (Anthropic) gọi Azure OpenAI 1 lần / chunk; bài viết đặt
ở đầu prompt nên các chunk cùng bài tái dùng prompt cache. Kết quả ghi dần vào
`contextual.cache_path` -> chạy lại sẽ resume, không gọi lại chunk đã có.

Usage: python scripts/build_index.py
"""
import csv
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import faiss
import numpy as np
from pyvi import ViTokenizer
from sentence_transformers import SentenceTransformer

from src.config import load_config
from src.retrieval.chunking import chunk_key, chunk_text

csv.field_size_limit(10 ** 8)  # content bài báo có thể rất dài

_CTX_SYSTEM = (
    "Bạn là trợ lý tạo ngữ cảnh cho một đoạn trích từ bài viết y khoa tiếng Việt, "
    "phục vụ việc tìm kiếm."
)
_CTX_USER = (
    "Đây là đoạn cần đặt vào ngữ cảnh của toàn bài:\n<chunk>\n{chunk}\n</chunk>\n"
    "Hãy viết 1-2 câu tiếng Việt NGẮN GỌN nêu ngữ cảnh của đoạn này trong toàn bài "
    "để cải thiện việc tìm kiếm. Chỉ trả về câu ngữ cảnh, không thêm gì khác."
)


def read_rows(src: dict):
    """Yield dict {text, title, source, url} cho từng tài liệu của một nguồn."""
    path = ROOT / src["path"]
    if not path.exists():
        print(f"[skip] không thấy {path}")
        return
    if src["format"] == "csv":
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                yield _map_row(row, src)
    elif src["format"] == "jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield _map_row(json.loads(line), src)
    else:
        raise ValueError(f"format không hỗ trợ: {src['format']}")


def _map_row(row: dict, src: dict) -> dict:
    return {
        "text": row.get(src["text_field"]) or "",
        "title": row.get(src.get("title_field", ""), "") or "",
        "source": row.get(src.get("source_field", ""), "") or "unknown",
        "url": row.get(src.get("url_field", ""), "") or "",
    }


def collect_docs(cfg: dict) -> list[dict]:
    """Đọc mọi nguồn, cắt chunk, (tùy chọn) lọc theo gazetteer tim mạch.

    Trả list doc: {title, source, url, text, chunks:[...]}.
    """
    ccfg = cfg["corpus"]
    keep = None
    if ccfg.get("filter", {}).get("enabled"):
        from src.guard.ner import GazetteerNER
        ner = GazetteerNER()
        keep = lambda c: bool(ner.extract(c))  # noqa: E731

    docs = []
    for src in ccfg["sources"]:
        n_docs = n_chunks = 0
        for row in read_rows(src):
            chunks = chunk_text(row["text"], ccfg["chunk"])
            if keep is not None:
                chunks = [c for c in chunks if keep(c)]
            if chunks:
                docs.append({**row, "chunks": chunks})
                n_chunks += len(chunks)
            n_docs += 1
        print(f"{src['path']}: {n_docs} docs -> {n_chunks} chunks"
              f"{' (đã lọc tim mạch)' if keep else ''}")
    return docs


def load_context_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["k"]] = rec["ctx"]
    return cache


def generate_contexts(docs: list[dict], cfg: dict) -> dict:
    """Sinh ngữ cảnh cho mọi chunk qua Azure OpenAI (song song theo tài liệu).

    Resume từ cache_path. Chunk lỗi -> không có ngữ cảnh (fallback title lúc embed).
    """
    from concurrent.futures import ThreadPoolExecutor

    from src.llm import AzureChat

    cctx = cfg["contextual"]
    cache_path = ROOT / cctx["cache_path"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_context_cache(cache_path)
    client = AzureChat(cfg)
    lock = threading.Lock()
    cache_file = open(cache_path, "a", encoding="utf-8")
    max_doc_chars, max_tokens = cctx["max_doc_chars"], cctx["max_tokens"]

    def process_doc(doc: dict):
        # Bài viết = prefix tĩnh -> chunk cùng bài tái dùng prompt cache.
        article = f"<document>\n{doc['text'][:max_doc_chars]}\n</document>"
        for chunk in doc["chunks"]:
            key = chunk_key(doc["url"], doc["source"], chunk)
            with lock:
                if key in cache:
                    continue
            try:
                ctx = client.chat(
                    [
                        {"role": "system", "content": _CTX_SYSTEM},
                        {"role": "user", "content": article},
                        {"role": "user", "content": _CTX_USER.format(chunk=chunk)},
                    ],
                    max_tokens=max_tokens,
                )
            except Exception as err:
                print(f"[ctx-fail] {key[:8]}: {err}")
                continue
            with lock:
                cache[key] = ctx
                cache_file.write(json.dumps({"k": key, "ctx": ctx}, ensure_ascii=False) + "\n")
                cache_file.flush()

    try:
        from tqdm import tqdm
        with ThreadPoolExecutor(max_workers=cctx["workers"]) as pool:
            list(tqdm(pool.map(process_doc, docs), total=len(docs), desc="contextual"))
    finally:
        cache_file.close()
    return cache


def main():
    cfg = load_config()
    rcfg = cfg["retrieval"]

    docs = collect_docs(cfg)
    total = sum(len(d["chunks"]) for d in docs)
    print(f"Tổng: {len(docs)} docs, {total} chunks")
    if not docs:
        print("Không có chunk nào. Kiểm tra config `corpus.sources`.")
        return

    contexts = generate_contexts(docs, cfg) if cfg.get("contextual", {}).get("enabled") else {}

    meta = []          # metadata (text thô) đưa vào index
    embed_texts = []   # bản (ngữ cảnh + chunk) đã tách từ để encode
    for doc in docs:
        for chunk in doc["chunks"]:
            ctx = contexts.get(chunk_key(doc["url"], doc["source"], chunk), "")
            # Prefix: ngữ cảnh LLM nếu có, không thì title (fallback).
            prefix = ctx or doc["title"]
            embed_text = f"{prefix}. {chunk}" if prefix else chunk
            embed_texts.append(ViTokenizer.tokenize(embed_text))
            meta.append({
                "text": chunk, "source": doc["source"],
                "url": doc["url"], "title": doc["title"], "context": ctx,
            })

    model = SentenceTransformer(rcfg["embedding_model"])
    emb = model.encode(embed_texts, normalize_embeddings=True,
                       show_progress_bar=True, batch_size=64)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.asarray(emb, dtype="float32"))

    index_path = ROOT / rcfg["index_path"]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    (ROOT / rcfg["metadata_path"]).write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved index -> {index_path} ({len(meta)} chunks)")


if __name__ == "__main__":
    main()
