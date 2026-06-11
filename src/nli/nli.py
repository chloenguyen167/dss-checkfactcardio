"""NLI Classification: đánh giá quan hệ Claim <=> Evidence.

premise = evidence, hypothesis = claim.
Output 3 nhãn chuẩn hóa: support (entailment), refute (contradiction),
neutral. Ensemble = trung bình softmax của các model trong config.
"""
from dataclasses import dataclass

# Map tên nhãn của từng model về nhãn chuẩn của pipeline
LABEL_MAP = {
    "entailment": "support",
    "contradiction": "refute",
    "neutral": "neutral",
}


@dataclass
class NLIResult:
    support: float
    refute: float
    neutral: float

    @property
    def label(self) -> str:
        return max(("support", "refute", "neutral"), key=lambda k: getattr(self, k))

    @property
    def confidence(self) -> float:
        return getattr(self, self.label)


class NLIEnsemble:
    def __init__(self, cfg: dict):
        ncfg = cfg["nli"]
        self.model_names = ncfg["models"]
        self.max_length = ncfg.get("max_length", 512)
        self._pipes = None

    def _load(self):
        if self._pipes is None:
            from transformers import pipeline

            self._pipes = [
                pipeline("text-classification", model=name, top_k=None)
                for name in self.model_names
            ]

    def classify(self, claim_en: str, evidence_en: str) -> NLIResult:
        self._load()
        agg = {"support": 0.0, "refute": 0.0, "neutral": 0.0}
        for pipe in self._pipes:
            scores = pipe(
                {"text": evidence_en, "text_pair": claim_en},
                truncation=True, max_length=self.max_length,
            )
            for s in scores:
                key = LABEL_MAP.get(s["label"].lower())
                if key:
                    agg[key] += s["score"]
        n = len(self._pipes)
        return NLIResult(agg["support"] / n, agg["refute"] / n, agg["neutral"] / n)
