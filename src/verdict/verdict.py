"""Verdict: rule-based trên aggregated scores.

Triết lý: nhãn NEUTRAL = "evidence không nói gì về claim" -> bỏ phiếu trắng,
KHÔNG làm loãng tín hiệu support/refute. Vì vậy:

  1. Gate sự hiện diện directional: phải có ÍT NHẤT một evidence support hoặc
     refute đủ mạnh (weight tuyệt đối >= min_directional). Nếu không -> claim
     không được evidence đề cập -> INSUFFICIENT.
  2. Quyết định theo tỉ lệ support vs refute trong phần directional (bỏ neutral
     khỏi mẫu số). Bên thắng >= decision_threshold -> SUPPORTED/REFUTED, ngược
     lại (giằng co) -> INSUFFICIENT.
"""
from dataclasses import dataclass

from ..aggregation.aggregator import AggregatedScores


@dataclass
class Verdict:
    label: str        # SUPPORTED | REFUTED | INSUFFICIENT_EVIDENCE
    confidence: float
    rationale: str    # lý do ngắn (cho debug/báo cáo)


class VerdictEngine:
    def __init__(self, cfg: dict):
        vcfg = cfg["verdict"]
        self.decision_threshold = vcfg.get("decision_threshold", 0.6)
        self.min_directional = vcfg.get("min_directional", 0.15)
        self.min_evidence = cfg["aggregation"].get("min_evidence", 2)

    def decide(self, agg: AggregatedScores) -> Verdict:
        n = len(agg.judgments)
        if n < self.min_evidence:
            return Verdict("INSUFFICIENT_EVIDENCE", 1.0,
                           f"Chỉ tìm được {n} evidence (< {self.min_evidence}).")

        # 1. Có evidence directional đủ mạnh không? (ngưỡng tuyệt đối trên weight thô)
        best_directional = max(agg.best_support, agg.best_refute)
        if best_directional < self.min_directional:
            return Verdict("INSUFFICIENT_EVIDENCE", agg.neutral,
                           "Không evidence nào trực tiếp ủng hộ/bác bỏ claim "
                           f"(directional mạnh nhất={best_directional:.2f} "
                           f"< {self.min_directional}).")

        # 2. So support vs refute trong phần directional (bỏ neutral)
        directional = agg.raw_support + agg.raw_refute
        support_share = agg.raw_support / directional
        refute_share = agg.raw_refute / directional

        if support_share >= self.decision_threshold:
            return Verdict("SUPPORTED", support_share,
                           f"support chiếm {support_share:.0%} phần directional "
                           f"(raw S={agg.raw_support:.2f}, R={agg.raw_refute:.2f}).")
        if refute_share >= self.decision_threshold:
            return Verdict("REFUTED", refute_share,
                           f"refute chiếm {refute_share:.0%} phần directional "
                           f"(raw S={agg.raw_support:.2f}, R={agg.raw_refute:.2f}).")
        return Verdict("INSUFFICIENT_EVIDENCE", max(agg.neutral, 1 - abs(support_share - refute_share)),
                       f"support/refute giằng co "
                       f"(raw S={agg.raw_support:.2f}, R={agg.raw_refute:.2f}).")
