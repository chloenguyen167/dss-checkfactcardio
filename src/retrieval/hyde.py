"""HyDE (Hypothetical Document Embeddings) — query-time.

Với mỗi claim, LLM sinh một đoạn "bằng chứng giả định" như thể trích từ tài
liệu y khoa. Ta embed ĐOẠN NÀY (thay vì claim thô) để retrieve — đoạn giả định
gần với văn phong evidence trong corpus hơn nên khớp tốt hơn.

NLI vẫn dùng claim gốc (HyDE chỉ định hình bước retrieval).
Không có Azure / lỗi -> trả claim gốc (fallback an toàn).
"""

_PROMPT = (
    "Viết một đoạn văn bản y khoa NGẮN (2-3 câu) bằng tiếng Việt, trình bày thông "
    "tin/bằng chứng liên quan trực tiếp đến khẳng định dưới đây, như thể trích từ "
    "một tài liệu y khoa đáng tin cậy. Không phán xét đúng/sai, chỉ nêu nội dung "
    "liên quan. Chỉ trả về đoạn văn, không thêm gì khác.\n\nKhẳng định: {claim}"
)


class HyDE:
    def __init__(self, cfg: dict, client):
        self.client = client
        self.max_tokens = cfg["hyde"].get("max_tokens", 200)

    def generate(self, claim_vi: str) -> str:
        try:
            out = self.client.chat(
                [{"role": "user", "content": _PROMPT.format(claim=claim_vi)}],
                max_tokens=self.max_tokens,
            )
            return out or claim_vi
        except Exception:
            return claim_vi  # fallback: dùng claim gốc để retrieve
