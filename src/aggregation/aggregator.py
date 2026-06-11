"""Aggregation: tổng hợp kết quả NLI từ nhiều evidence.

Mỗi evidence đóng góp weight = retrieval_score * nli_confidence vào nhãn NLI
của nó. Giữ cả:
  - support/refute/neutral: tỉ trọng chuẩn hóa (tổng = 1) để hiển thị.
  - raw_*: tổng weight thô (chưa chuẩn hóa) để verdict gate theo ngưỡng tuyệt đối.
  - best_support / best_refute: weight của evidence directional mạnh nhất.
"""
from dataclasses import dataclass, field

from ..nli.nli import NLIResult
from ..retrieval.retriever import Evidence


@dataclass
class EvidenceJudgment:
    evidence: Evidence
    nli: NLIResult
    weight: float          # retrieval_score * nli_confidence


@dataclass
class AggregatedScores:
    support: float         # tỉ trọng chuẩn hóa
    refute: float
    neutral: float
    raw_support: float = 0.0   # tổng weight thô
    raw_refute: float = 0.0
    raw_neutral: float = 0.0
    best_support: float = 0.0  # weight evidence support mạnh nhất
    best_refute: float = 0.0
    judgments: list[EvidenceJudgment] = field(default_factory=list)


class Aggregator:
    def __init__(self, cfg: dict):
        self.min_evidence = cfg["aggregation"].get("min_evidence", 2)

    def aggregate(self, pairs: list[tuple[Evidence, NLIResult]]) -> AggregatedScores:
        raw = {"support": 0.0, "refute": 0.0, "neutral": 0.0}
        best = {"support": 0.0, "refute": 0.0}
        judgments = []
        for ev, nli in pairs:
            # retrieval_score (cosine) có thể âm nhẹ -> chặn về 0
            w = max(ev.retrieval_score, 0.0) * nli.confidence
            raw[nli.label] += w
            if nli.label in best:
                best[nli.label] = max(best[nli.label], w)
            judgments.append(EvidenceJudgment(ev, nli, w))

        total = sum(raw.values())
        norm = {k: (v / total if total > 0 else 0.0) for k, v in raw.items()}
        judgments.sort(key=lambda j: j.weight, reverse=True)
        return AggregatedScores(
            support=norm["support"], refute=norm["refute"], neutral=norm["neutral"],
            raw_support=raw["support"], raw_refute=raw["refute"], raw_neutral=raw["neutral"],
            best_support=best["support"], best_refute=best["refute"],
            judgments=judgments,
        )
