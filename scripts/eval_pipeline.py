"""Đánh giá verdict cuối của pipeline trên test set có nhãn.

Quy trình: đọc data/test_claims.csv (claim, gold_verdict) -> chạy pipeline ->
so dự đoán vs nhãn vàng -> in accuracy, precision/recall/F1 từng lớp,
macro-F1, weighted-F1 và confusion matrix.

Usage:
    python scripts/eval_pipeline.py [--data data/test_claims.csv]

Claim bị Guard reject sẽ được tính là dự đoán "GUARD_REJECT" (không khớp lớp
verdict nào) -> coi như sai, vẫn vào confusion matrix để thấy rõ.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.pipeline import FactCheckPipeline

LABELS = ["SUPPORTED", "REFUTED", "INSUFFICIENT_EVIDENCE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "test_claims.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    pipe = FactCheckPipeline()

    preds, golds = [], []
    print(f"Đánh giá {len(df)} claim...\n")
    for _, row in df.iterrows():
        r = pipe.run(row["claim"])
        if not r.guard.valid:
            pred = "GUARD_REJECT"
        else:
            pred = r.verdict.label
        preds.append(pred)
        golds.append(row["gold_verdict"])
        mark = "OK " if pred == row["gold_verdict"] else "XX "
        print(f"{mark} gold={row['gold_verdict']:<22} pred={pred:<22} | {row['claim']}")

    # Nhãn xuất hiện (gồm GUARD_REJECT nếu có) để confusion matrix đầy đủ
    all_labels = LABELS + (["GUARD_REJECT"] if "GUARD_REJECT" in preds else [])

    print("\n" + "=" * 60)
    print(f"Accuracy      : {accuracy_score(golds, preds):.3f}")
    print(f"Macro-F1      : {f1_score(golds, preds, labels=LABELS, average='macro', zero_division=0):.3f}")
    print(f"Weighted-F1   : {f1_score(golds, preds, labels=LABELS, average='weighted', zero_division=0):.3f}")

    print("\n--- Precision / Recall / F1 từng lớp ---")
    print(classification_report(golds, preds, labels=LABELS, zero_division=0))

    print("--- Confusion matrix (hàng = gold, cột = pred) ---")
    cm = confusion_matrix(golds, preds, labels=all_labels)
    header = "gold\\pred".ljust(22) + "".join(l[:10].ljust(12) for l in all_labels)
    print(header)
    for label, row in zip(all_labels, cm):
        print(label.ljust(22) + "".join(str(v).ljust(12) for v in row))


if __name__ == "__main__":
    main()
