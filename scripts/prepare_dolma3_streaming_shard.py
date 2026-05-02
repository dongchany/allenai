#!/usr/bin/env python3
"""Stream a small Dolma3 shard from Hugging Face and tokenize it for OLMo-core."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


DEFAULT_DATA_FILES = [
    "data/common_crawl-education_and_jobs-*/*.jsonl.zst",
    "data/common_crawl-science_math_and_technology-*/*.jsonl.zst",
    "data/common_crawl-literature-*/*.jsonl.zst",
    "data/common_crawl-software_development-*/*.jsonl.zst",
    "data/common_crawl-art_and_design-*/*.jsonl.zst",
]

BLOCKLIST_TERMS = (
    "porn",
    "xxx",
    "sex cam",
    "slutroulette",
    "onlyfans",
)


def parse_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {}
    return metadata if isinstance(metadata, dict) else {}


def should_keep(row: dict[str, Any], *, min_chars: int, min_lang_score: float) -> bool:
    text = row.get("text")
    if not isinstance(text, str) or len(text) < min_chars:
        return False

    lowered = text[:5000].lower()
    if any(term in lowered for term in BLOCKLIST_TERMS):
        return False

    metadata = parse_metadata(row)
    lang = metadata.get("lang") or {}
    if isinstance(lang, dict) and lang.get("en", 0.0) < min_lang_score:
        return False

    if metadata.get("weborganizer_max") == "__label__adult_content":
        return False

    weborganizer = metadata.get("weborganizer") or {}
    if isinstance(weborganizer, dict) and (weborganizer.get("__label__adult_content") or 0.0) > 0.15:
        return False

    return True


def write_tokens(path: Path, tokens: list[int]) -> None:
    arr = np.asarray(tokens, dtype=np.uint32)
    arr.tofile(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="allenai/dolma3_mix-150B-1025")
    parser.add_argument("--tokenizer-id", default="allenai/dolma2-tokenizer")
    parser.add_argument(
        "--data-files",
        nargs="+",
        default=DEFAULT_DATA_FILES,
        help="Hugging Face dataset data_files patterns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/pretrain/dolma3_300m_smoke"),
    )
    parser.add_argument("--train-tokens", type=int, default=8_388_608)
    parser.add_argument("--validation-tokens", type=int, default=524_288)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--min-lang-score", type=float, default=0.80)
    parser.add_argument("--max-docs", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError(f"Tokenizer {args.tokenizer_id!r} has no EOS token")

    dataset = load_dataset(
        args.dataset,
        data_files=args.data_files,
        split="train",
        streaming=True,
    )

    target_tokens = args.train_tokens + args.validation_tokens
    tokens: list[int] = []
    kept_docs = 0
    seen_docs = 0
    samples_path = args.output_dir / "sample_texts.jsonl"
    with samples_path.open("w", encoding="utf-8") as samples:
        for row in dataset:
            seen_docs += 1
            if args.max_docs and seen_docs > args.max_docs:
                break
            if not should_keep(row, min_chars=args.min_chars, min_lang_score=args.min_lang_score):
                continue

            text = row["text"]
            doc_tokens = tokenizer.encode(text, add_special_tokens=False)
            if not doc_tokens:
                continue
            tokens.extend(doc_tokens)
            tokens.append(eos)
            kept_docs += 1

            if kept_docs <= 200:
                metadata = parse_metadata(row)
                samples.write(
                    json.dumps(
                        {
                            "id": row.get("id"),
                            "chars": len(text),
                            "lang": metadata.get("lang"),
                            "weborganizer_max": metadata.get("weborganizer_max"),
                            "preview": text[:300],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            if len(tokens) >= target_tokens:
                break

    if len(tokens) < target_tokens:
        raise RuntimeError(
            f"Only collected {len(tokens):,} tokens from {kept_docs:,}/{seen_docs:,} docs; "
            f"target was {target_tokens:,}"
        )

    train = tokens[: args.train_tokens]
    validation = tokens[args.train_tokens : target_tokens]
    write_tokens(args.output_dir / "train.npy", train)
    write_tokens(args.output_dir / "validation.npy", validation)

    manifest = {
        "dataset": args.dataset,
        "data_files": args.data_files,
        "tokenizer_id": args.tokenizer_id,
        "train_tokens": len(train),
        "validation_tokens": len(validation),
        "kept_docs": kept_docs,
        "seen_docs": seen_docs,
        "min_chars": args.min_chars,
        "min_lang_score": args.min_lang_score,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
