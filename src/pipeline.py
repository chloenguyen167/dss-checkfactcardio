"""Orchestrator: nối 7 bước của pipeline fact-checking.

Input -> Guard -> Dịch VI->EN -> RAG Retrieval -> NLI -> Aggregation
      -> Verdict -> Explanation (tiếng Việt).
"""
from dataclasses import dataclass, field

from .aggregation import AggregatedScores, Aggregator
from .config import load_config
from .explanation import Explainer
from .guard import Guard, GuardResult
from .nli import NLIEnsemble
from .retrieval import Retriever
from .translation import Translator
from .verdict import Verdict, VerdictEngine


@dataclass
class PipelineResult:
    claim_vi: str
    guard: GuardResult
    claim_en: str | None = None
    aggregated: AggregatedScores | None = None
    verdict: Verdict | None = None
    explanation: str | None = None


class FactCheckPipeline:
    def __init__(self, config_path: str | None = None):
        cfg = load_config(config_path)
        self.cfg = cfg
        self.guard = Guard(cfg)
        self.translator = Translator(cfg)
        self.retriever = Retriever(cfg)
        self.nli = NLIEnsemble(cfg)
        self.aggregator = Aggregator(cfg)
        self.verdict_engine = VerdictEngine(cfg)
        self.explainer = Explainer(cfg)

    def run(self, claim_vi: str) -> PipelineResult:
        # 1-2. Guard (tiếng Việt)
        guard_result = self.guard.check(claim_vi)
        result = PipelineResult(claim_vi=claim_vi, guard=guard_result)
        if not guard_result.valid:
            return result

        # Gate: dịch + chuẩn hóa VI -> EN
        result.claim_en = self.translator.vi2en(claim_vi)

        # 3. RAG retrieval
        evidences = self.retriever.retrieve(result.claim_en)

        # 4. NLI từng cặp (claim, evidence)
        pairs = [(ev, self.nli.classify(result.claim_en, ev.text)) for ev in evidences]

        # 5. Aggregation
        result.aggregated = self.aggregator.aggregate(pairs)

        # 6. Verdict
        result.verdict = self.verdict_engine.decide(result.aggregated)

        # 7. Explanation (tiếng Việt)
        result.explanation = self.explainer.explain(
            claim_vi, result.claim_en, result.verdict, result.aggregated
        )
        return result
