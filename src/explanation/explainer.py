"""LLM Explanation: sinh giải thích tiếng Việt cho người dùng.

mode=template : ghép câu từ verdict + evidence, 0 model (nhẹ nhất).
mode=ollama   : LLM local qua Ollama (qwen2.5/llama3.1) — giải thích tự nhiên hơn.
"""
from ..aggregation.aggregator import AggregatedScores
from ..verdict.verdict import Verdict

VERDICT_VI = {
    "SUPPORTED": "ĐƯỢC ỦNG HỘ",
    "REFUTED": "BỊ BÁC BỎ",
    "INSUFFICIENT_EVIDENCE": "KHÔNG ĐỦ BẰNG CHỨNG",
}

OPENING = {
    "SUPPORTED": "Các bằng chứng tìm được ủng hộ khẳng định này.",
    "REFUTED": "Claim này bị bác bỏ. Các bằng chứng tìm được cho thấy khẳng định này "
               "không đúng với hiểu biết y khoa hiện tại.",
    "INSUFFICIENT_EVIDENCE": "Chưa đủ bằng chứng rõ ràng để kết luận khẳng định này "
                             "đúng hay sai.",
}


class Explainer:
    def __init__(self, cfg: dict):
        ecfg = cfg["explanation"]
        self.mode = ecfg.get("mode", "template")
        self.ollama_model = ecfg.get("ollama_model", "qwen2.5:7b")

    def explain(self, claim_vi: str, claim_en: str,
                verdict: Verdict, agg: AggregatedScores, top_n: int = 3) -> str:
        if self.mode == "ollama":
            try:
                return self._ollama(claim_vi, claim_en, verdict, agg, top_n)
            except Exception:
                pass  # Ollama không chạy -> dùng template
        return self._template(claim_vi, verdict, agg, top_n)

    def _template(self, claim_vi: str, verdict: Verdict,
                  agg: AggregatedScores, top_n: int) -> str:
        lines = [
            f"**Kết luận: {VERDICT_VI[verdict.label]}** "
            f"(độ tin cậy: {verdict.confidence:.2f})",
            "",
            OPENING[verdict.label],
            "",
            "**Bằng chứng chính:**",
        ]
        for i, j in enumerate(agg.judgments[:top_n], 1):
            rel = {"support": "ủng hộ", "refute": "bác bỏ", "neutral": "trung lập"}[j.nli.label]
            src = f" — {j.evidence.source}" if j.evidence.source != "unknown" else ""
            lines.append(f"{i}. ({rel}, {j.nli.confidence:.2f}) \"{j.evidence.text}\"{src}")

        urls = [j.evidence.url for j in agg.judgments[:top_n] if j.evidence.url]
        if urls:
            lines += ["", "**Nguồn tham khảo:**"]
            lines += [f"- {u}" for u in dict.fromkeys(urls)]

        lines += ["", "_Lưu ý: kết quả chỉ mang tính tham khảo, không thay thế "
                      "tư vấn y khoa chuyên nghiệp._"]
        return "\n".join(lines)

    def _ollama(self, claim_vi: str, claim_en: str, verdict: Verdict,
                agg: AggregatedScores, top_n: int) -> str:
        import ollama

        evidence_block = "\n".join(
            f"- [{j.nli.label}, {j.nli.confidence:.2f}] {j.evidence.text} "
            f"(nguồn: {j.evidence.source})"
            for j in agg.judgments[:top_n]
        )
        prompt = f"""Bạn là trợ lý kiểm chứng thông tin y khoa. Hãy giải thích NGẮN GỌN bằng tiếng Việt cho người dùng phổ thông.

Claim (tiếng Việt): {claim_vi}
Claim (tiếng Anh): {claim_en}
Kết luận của hệ thống: {verdict.label} (độ tin cậy {verdict.confidence:.2f})

Bằng chứng:
{evidence_block}

Yêu cầu: 3-5 câu, giải thích vì sao đi đến kết luận trên dựa vào bằng chứng, nhắc nguồn, kết thúc bằng lưu ý kết quả chỉ mang tính tham khảo. KHÔNG thay đổi kết luận."""
        resp = ollama.chat(model=self.ollama_model,
                           messages=[{"role": "user", "content": prompt}])
        return resp["message"]["content"]
