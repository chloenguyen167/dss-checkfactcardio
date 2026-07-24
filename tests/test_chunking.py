"""Test cắt chunk + khóa cache + HyDE fallback (thuần Python, không cần model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.chunking import chunk_key, chunk_text, split_sentences
from src.retrieval.hyde import HyDE

CFG = {"max_sentences": 4, "overlap_sentences": 1, "max_chars": 700, "min_chars": 40}


def test_split_sentences():
    s = split_sentences("Câu một. Câu hai! Câu ba?  Câu bốn…")
    assert s == ["Câu một.", "Câu hai!", "Câu ba?", "Câu bốn…"]
    assert split_sentences("") == []


def test_chunk_overlap_and_coverage():
    sents = [f"Đây là câu số {i} trong bài viết y khoa tim mạch." for i in range(10)]
    chunks = chunk_text(" ".join(sents), CFG)
    assert len(chunks) >= 3
    # overlap: câu cuối chunk 0 xuất hiện lại ở đầu chunk 1 (step = 3)
    assert "câu số 3" in chunks[1]
    # bao phủ tới câu cuối
    assert "câu số 9" in chunks[-1]


def test_chunk_drops_too_short():
    assert chunk_text("Ngắn.", CFG) == []


def test_chunk_key_stable_and_distinct():
    k1 = chunk_key("http://a", "src", "đoạn văn")
    assert k1 == chunk_key("http://a", "src", "đoạn văn")     # ổn định
    assert k1 != chunk_key("http://a", "src", "đoạn khác")    # theo nội dung
    assert k1 != chunk_key("http://b", "src", "đoạn văn")     # theo url


class _RaisingClient:
    def chat(self, *a, **k):
        raise RuntimeError("no azure")


class _OkClient:
    def chat(self, *a, **k):
        return "Đoạn giả định về tim mạch."


def test_hyde_fallback_to_claim():
    h = HyDE({"hyde": {"max_tokens": 50}}, _RaisingClient())
    assert h.generate("Ăn muối gây cao huyết áp") == "Ăn muối gây cao huyết áp"


def test_hyde_returns_generated():
    h = HyDE({"hyde": {"max_tokens": 50}}, _OkClient())
    assert h.generate("Ăn muối gây cao huyết áp") == "Đoạn giả định về tim mạch."


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All chunking tests passed.")
