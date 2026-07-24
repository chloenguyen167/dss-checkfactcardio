"""Orchestrator: nối các bước của pipeline fact-checking (tiếng Việt end-to-end).

Input -> Guard -> RAG Retrieval -> NLI -> Aggregation -> Verdict
      -> Explanation. Corpus và NLI đều tiếng Việt nên KHÔNG dịch VI->EN.
"""
from dataclasses import dataclass

from .aggregation import AggregatedScores, Aggregator
from .config import load_config
from .explanation import Explainer
from .guard import Guard, GuardResult
from .nli import NLIEnsemble
from .retrieval import Retriever
from .verdict import Verdict, VerdictEngine


@dataclass
class PipelineResult:
    claim_vi: str
    guard: GuardResult
    aggregated: AggregatedScores | None = None
    verdict: Verdict | None = None
    explanation: str | None = None


class FactCheckPipeline:
    def __init__(self, config_path: str | None = None):
        cfg = load_config(config_path)
        self.cfg = cfg
        self.guard = Guard(cfg)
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

        # 3. RAG retrieval (tiếng Việt)
        evidences = self.retriever.retrieve(claim_vi)

        # 4. NLI từng cặp (claim, evidence) — cùng tiếng Việt
        pairs = [(ev, self.nli.classify(claim_vi, ev.text)) for ev in evidences]

        # 5. Aggregation
        result.aggregated = self.aggregator.aggregate(pairs)

        # 6. Verdict
        result.verdict = self.verdict_engine.decide(result.aggregated)

        # 7. Explanation (tiếng Việt)
        result.explanation = self.explainer.explain(
            claim_vi, claim_vi, result.verdict, result.aggregated
        )
        return result
