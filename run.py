"""CLI chạy nhanh pipeline. Usage: python run.py "claim cần kiểm chứng"."""
import sys
from pathlib import Path

# Windows console mặc định cp1252 -> ép UTF-8 để in được tiếng Việt
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import FactCheckPipeline


def main():
    if len(sys.argv) < 2:
        print('Usage: python run.py "Ăn nhiều muối gây cao huyết áp"')
        sys.exit(1)
    claim = " ".join(sys.argv[1:])

    pipe = FactCheckPipeline()
    r = pipe.run(claim)

    print(f"\nClaim: {r.claim_vi}")
    if not r.guard.valid:
        print(f"[GUARD REJECT] stage={r.guard.stage} reason={r.guard.reason}")
        print(r.guard.message)
        return

    print(f"[GUARD OK] confidence={r.guard.confidence:.2f} "
          f"entities={[e.text for e in r.guard.entities]}")
    print(f"EN: {r.claim_en}")
    print(f"\n=== VERDICT: {r.verdict.label} (conf={r.verdict.confidence:.2f}) ===")
    print(f"scores: support={r.aggregated.support:.2f} "
          f"refute={r.aggregated.refute:.2f} neutral={r.aggregated.neutral:.2f}")
    print()
    print(r.explanation)


if __name__ == "__main__":
    main()
