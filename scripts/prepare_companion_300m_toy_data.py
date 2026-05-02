#!/usr/bin/env python3
"""Prepare a small Dolma2-tokenized corpus for Companion 300M smoke training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


DOCS = [
    "用户记忆：用户最近在找工作；用户不喜欢被教育；用户喜欢轻松直接的安慰。\n用户：我今天面试又失败了。\n助手：哎，那种一下子泄气的感觉真的很难受。先别急着复盘，今天先让我陪你缓一下，好不好？",
    "用户记忆：用户喜欢英文陪练，也喜欢简短反馈。\n用户：Can we practice a little English today?\n助手：Of course. Tell me one tiny thing about your day, and I will help you make it sound natural.",
    "语言模型从大量文本中学习词语、句子和上下文之间的统计规律。训练时，模型根据前面的 token 预测下一个 token，并通过损失函数更新参数。",
    "A well prepared training run checks data loading, tokenizer compatibility, model initialization, checkpoint saving, checkpoint resume, and sample generation before scaling up.",
    "用户：我只是想吐槽一下，不想听大道理。\n助手：懂，那我先不分析。你就说，我在这儿听着，今天谁又让你这么烦了？",
    "用户记忆：用户最近睡眠不好。\n用户：我又熬到凌晨三点。\n助手：先别骂自己了。你现在只要做一件小事：把灯调暗，手机放远一点，我陪你把脑子慢慢降下来。",
    "Scientific articles, books, code, encyclopedic text, and dialogue-like documents form different parts of a balanced pretraining mix.",
    "def train_step(model, batch, optimizer):\n    loss = model(batch).loss\n    loss.backward()\n    optimizer.step()\n    optimizer.zero_grad()\n    return loss.item()",
    "用户：我今天突然很开心。\n助手：那太好了吧。快跟我说说，是发生了什么小好事？我想认真替你开心一下。",
    "用户记忆：用户要求删除一条记忆。\n用户：把我前任相关的记忆删掉。\n助手：好，我会把这条记忆移除。以后我不会主动提这件事。",
]


def build_tokens(tokenizer_id: str, target_tokens: int) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError(f"Tokenizer {tokenizer_id!r} has no EOS token")

    token_buffer: list[int] = []
    doc_idx = 0
    while len(token_buffer) < target_tokens:
        doc = DOCS[doc_idx % len(DOCS)]
        token_buffer.extend(tokenizer.encode(doc, add_special_tokens=False))
        token_buffer.append(eos)
        doc_idx += 1

    return np.asarray(token_buffer[:target_tokens], dtype=np.uint32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/pretrain/companion_300m_toy"),
    )
    parser.add_argument("--tokenizer-id", default="allenai/dolma2-tokenizer")
    parser.add_argument("--train-tokens", type=int, default=4_194_304)
    parser.add_argument("--val-tokens", type=int, default=262_144)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = build_tokens(args.tokenizer_id, args.train_tokens)
    val = build_tokens(args.tokenizer_id, args.val_tokens)

    train_path = args.output_dir / "train.npy"
    val_path = args.output_dir / "validation.npy"
    train.tofile(train_path)
    val.tofile(val_path)

    print(f"Wrote {train.size:,} train tokens to {train_path}")
    print(f"Wrote {val.size:,} validation tokens to {val_path}")


if __name__ == "__main__":
    main()
