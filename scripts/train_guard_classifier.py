"""Fine-tune PhoBERT cho Guard classifier (tầng 3).

Usage:
    python scripts/train_guard_classifier.py [--data data/guard_train.csv] [--out models/guard_phobert]

Input được tách từ bằng pyvi (PhoBERT yêu cầu) và prepend feature NER.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from datasets import Dataset
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.guard.classifier import LABELS, build_input
from src.guard.ner import GazetteerNER


def prepare(df: pd.DataFrame, ner: GazetteerNER) -> pd.DataFrame:
    df = df.copy()
    df["input"] = df["text"].map(
        lambda t: ViTokenizer.tokenize(build_input(t, ner.features(t)))
    )
    df["label_id"] = df["label"].map(LABELS.index)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "guard_train.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "guard_phobert"))
    ap.add_argument("--base", default="vinai/phobert-base-v2")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    ner = GazetteerNER()
    df = prepare(df, ner)

    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label_id"], random_state=42
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    )

    def tokenize(batch):
        return tokenizer(batch["input"], truncation=True, max_length=256)

    train_ds = Dataset.from_pandas(train_df[["input", "label_id"]]).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df[["input", "label_id"]]).map(tokenize, batched=True)
    train_ds = train_ds.rename_column("label_id", "labels")
    val_ds = val_ds.rename_column("label_id", "labels")

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ROOT / "models" / "_guard_ckpt"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            learning_rate=2e-5,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            logging_steps=10,
            report_to="none",
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=metrics,
    )
    trainer.train()

    preds = np.argmax(trainer.predict(val_ds).predictions, axis=-1)
    print(classification_report(val_df["label_id"], preds, target_names=LABELS, zero_division=0))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
