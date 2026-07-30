"""Cắt tài liệu thành chunk câu chồng lấp (thuần Python, không phụ thuộc ML).

Tách riêng để build_index dùng và để test không cần faiss/torch.
"""
import hashlib
import re

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return [s for s in _SENT_SPLIT.split(text) if s]


def chunk_text(text: str, cfg: dict) -> list[str]:
    """Cửa sổ trượt trên câu, chồng lấp `overlap_sentences`, cắt cứng `max_chars`."""
    sents = split_sentences(text)
    if not sents:
        return []
    size = cfg["max_sentences"]
    step = max(1, size - cfg["overlap_sentences"])
    max_chars, min_chars = cfg["max_chars"], cfg["min_chars"]
    chunks = []
    for i in range(0, len(sents), step):
        chunk = " ".join(sents[i:i + size])[:max_chars]
        if len(chunk) >= min_chars:
            chunks.append(chunk)
        if i + size >= len(sents):
            break
    return chunks


def chunk_key(url: str, source: str, chunk: str) -> str:
    """Khóa ổn định cho cache ngữ cảnh (resume build)."""
    return hashlib.sha1(f"{url or source}␟{chunk}".encode("utf-8")).hexdigest()
