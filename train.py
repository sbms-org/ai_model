#!/usr/bin/env python3
"""Train the from-scratch review summarizer.

Steps:
1. Load review dataset, clean text and strictly drop reviews containing PII.
2. Group by provider and deterministically split providers into train/eval.
3. Fit a deterministic vocabulary tokenizer and save `artifacts/tokenizer.json`.
4. Build weak-supervision targets with the deterministic extractive summarizer.
5. Train a small PyTorch GRU encoder-decoder with attention on CPU and save
   `artifacts/seq2seq.pt` plus `artifacts/config.json` and `train_report.json`.

`--preprocess-only` stops after step 3/4 and works without PyTorch.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from app.config import DEFAULT_ARTIFACT_DIR, Settings
from app.data import (
    ProviderGroup,
    dataset_fingerprint,
    load_dataset,
    split_groups,
)
from app.model import TORCH_AVAILABLE, build_model
from app.summarizer import extractive_summary, format_review_input
from app.tokenizer import VocabTokenizer, tokenize

PREPROCESS_VERSION = "preprocess-v1"
MODEL_ARCHITECTURE = "gru-seq2seq-attention"


def build_examples(
    groups: Sequence[ProviderGroup],
    *,
    max_reviews: int,
    max_chars: int,
    max_bullets: int,
) -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    for group in groups:
        reviews = group.to_summary_reviews()
        target = extractive_summary(
            group.provider_name,
            reviews,
            max_reviews=max_reviews,
            max_chars=max_chars,
            max_bullets=max_bullets,
        )["summary"]
        source = format_review_input(reviews, max_reviews=max_reviews, max_chars=max_chars)
        if source.strip() and target.strip():
            examples.append(
                {
                    "provider_id": group.provider_id,
                    "source": source,
                    "target": target,
                }
            )
    return examples


def train(
    args: argparse.Namespace,
) -> int:
    data_path = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env(artifact_dir=out_dir)

    groups, stats = load_dataset(data_path, drop_pii=True)
    train_groups, eval_groups = split_groups(groups, eval_ratio=args.eval_ratio)
    if not train_groups:
        print("No training providers found after cleaning.", file=sys.stderr)
        return 1

    examples = build_examples(
        train_groups,
        max_reviews=settings.default_max_reviews,
        max_chars=settings.default_max_chars,
        max_bullets=3,
    )
    if not examples:
        print("No training examples could be built.", file=sys.stderr)
        return 1

    corpus_texts: List[str] = []
    for group in train_groups:
        for review in group.reviews:
            if review.comment:
                corpus_texts.append(review.comment)
        corpus_texts.append(group.provider_name)
    tokenizer = VocabTokenizer.fit(
        corpus_texts,
        max_vocab=args.max_vocab,
        min_freq=args.min_freq,
        max_len=args.max_input_len,
    )
    tokenizer.save(out_dir / "tokenizer.json")

    records = [review for group in groups for review in group.reviews]
    fingerprint = dataset_fingerprint(records)

    config: Dict[str, Any] = {
        "model_version": settings.model_version,
        "architecture": {
            "type": MODEL_ARCHITECTURE,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
        },
        "tokenizer": {
            "vocab_size": tokenizer.size,
            "file": "tokenizer.json",
            "max_input_len": args.max_input_len,
            "max_output_len": args.max_output_len,
        },
        "training": {
            "preprocess_version": PREPROCESS_VERSION,
            "dataset": data_path.name,
            "dataset_sha256": fingerprint,
            "seed": args.seed,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "train_providers": len(train_groups),
            "eval_providers": len(eval_groups),
            "train_examples": len(examples),
            "cleaning_stats": stats,
        },
        "artifacts": {"checkpoint": "seq2seq.pt"},
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "cleaning_stats": stats,
        "total_providers": len(groups),
        "train_providers": len(train_groups),
        "eval_providers": len(eval_groups),
        "train_examples": len(examples),
        "vocab_size": tokenizer.size,
        "dataset_sha256": fingerprint,
        "preprocess_only": bool(args.preprocess_only),
    }

    if args.preprocess_only:
        (out_dir / "train_report.json").write_text(
            json.dumps({**summary, "torch_available": TORCH_AVAILABLE, "trained": False}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2))
        return 0

    if not TORCH_AVAILABLE:
        print(
            "PyTorch is not installed. Install requirements.txt to train, or run "
            "with --preprocess-only to generate tokenizer/config artifacts.",
            file=sys.stderr,
        )
        return 2

    import torch
    from torch import nn

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_num_threads(max(1, min(args.threads, 4)))

    encoded_examples: List[Dict[str, List[int]]] = []
    for example in examples:
        source_ids = tokenizer.encode(
            example["source"],
            add_bos=False,
            add_eos=True,
            max_len=args.max_input_len,
        )
        target_ids = tokenizer.encode(
            example["target"],
            add_bos=True,
            add_eos=True,
            max_len=args.max_output_len,
        )
        if source_ids and target_ids:
            encoded_examples.append({"source": source_ids, "target": target_ids})

    if not encoded_examples:
        print("No tokenized examples available.", file=sys.stderr)
        return 1

    model = build_model(
        vocab_size=tokenizer.size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    def pad_batch(rows: List[List[int]]) -> torch.Tensor:
        width = max(len(row) for row in rows)
        padded = [row + [tokenizer.pad_id] * (width - len(row)) for row in rows]
        return torch.tensor(padded, dtype=torch.long)

    batch_size = max(1, min(args.batch_size, len(encoded_examples)))
    epoch_losses: List[float] = []
    model.train()
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(encoded_examples)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(encoded_examples), batch_size):
            batch = encoded_examples[start : start + batch_size]
            source = pad_batch([item["source"] for item in batch])
            target = pad_batch([item["target"] for item in batch])
            target_input = target[:, :-1]
            expected = target[:, 1:]
            optimizer.zero_grad()
            logits = model(source, target_input)
            loss = criterion(logits.reshape(-1, tokenizer.size), expected.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        epoch_loss = round(total_loss / max(1, batches), 4)
        epoch_losses.append(epoch_loss)
        print(
            f"epoch {epoch + 1}/{args.epochs} loss={epoch_loss:.4f} "
            f"examples={len(encoded_examples)}",
            flush=True,
        )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_version": settings.model_version,
            "architecture": config["architecture"],
            "max_input_len": args.max_input_len,
            "max_output_len": args.max_output_len,
            "seed": args.seed,
        },
        out_dir / "seq2seq.pt",
    )

    report = {
        **summary,
        "torch_available": True,
        "trained": True,
        "epochs": args.epochs,
        "seed": args.seed,
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ServiceBook review summarizer")
    parser.add_argument("--data", default="data/seed_reviews.jsonl", help="JSONL/JSON review dataset")
    parser.add_argument("--out", default=str(DEFAULT_ARTIFACT_DIR), help="Artifact output directory")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--eval-ratio", type=float, default=0.25)
    parser.add_argument("--embed-dim", type=int, default=48)
    parser.add_argument("--hidden-dim", type=int, default=72)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-vocab", type=int, default=1500)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--max-input-len", type=int, default=160)
    parser.add_argument("--max-output-len", type=int, default=80)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Build tokenizer/config artifacts without PyTorch training",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))
