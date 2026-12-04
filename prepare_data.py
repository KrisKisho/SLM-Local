"""Prepare BPE tokenizer and uint16 binary shards for SLM pretraining."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterator

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

from config import SLMConfig


def parse_args() -> argparse.Namespace:
    cfg = SLMConfig()
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer and create train.bin / val.bin shards."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help=f"Number of TinyStories rows to load (default: {cfg.data.num_samples}). "
        "When --custom_txt is used, caps documents if specified.",
    )
    parser.add_argument(
        "--custom_txt",
        type=Path,
        default=None,
        help="Optional path to a local UTF-8 .txt file to use instead of TinyStories.",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=cfg.model.vocab_size,
        help=f"BPE vocabulary size (default: {cfg.model.vocab_size}).",
    )
    parser.add_argument(
        "--val_fraction",
        type=float,
        default=cfg.data.val_fraction,
        help=f"Validation split fraction (default: {cfg.data.val_fraction}).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=cfg.data.data_dir,
        help=f"Directory for tokenizer.json, train.bin, val.bin (default: {cfg.data.data_dir}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.train.seed,
        help=f"Random seed for deterministic train/val split (default: {cfg.train.seed}).",
    )
    return parser.parse_args()


def load_custom_texts(
    txt_path: Path,
    endoftext_token: str,
    max_samples: int | None = None,
) -> list[str]:
    """Load documents from a local text file while preserving clean document boundaries."""
    if not txt_path.exists():
        raise FileNotFoundError(f"Custom text file not found: {txt_path}")

    raw_text = txt_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Custom text file is empty: {txt_path}")

    if endoftext_token in raw_text:
        docs = [chunk.strip() for chunk in raw_text.split(endoftext_token) if chunk.strip()]
    else:
        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
        if len(paragraphs) >= 10:
            docs = paragraphs
        else:
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            if len(lines) >= 10:
                docs = lines
            else:
                chunk_size = 1024
                docs = [
                    raw_text[i : i + chunk_size]
                    for i in range(0, len(raw_text), chunk_size)
                    if raw_text[i : i + chunk_size].strip()
                ]

    if max_samples is not None:
        docs = docs[:max_samples]

    if len(docs) < 2:
        raise ValueError(
            "Custom text must yield at least 2 chunks/documents for a 90/10 train/val split."
        )
    return docs


def load_tinystories_texts(
    dataset_name: str,
    split: str,
    num_samples: int,
) -> list[str]:
    """Stream the first `num_samples` rows of TinyStories without downloading the full dataset."""
    print(f"Streaming first {num_samples:,} rows from '{dataset_name}' ({split})...")
    stream = load_dataset(dataset_name, split=split, streaming=True).take(num_samples)
    texts: list[str] = []
    with tqdm(total=num_samples, desc="Loading dataset") as pbar:
        for batch in stream.iter(batch_size=1000):
            batch_texts = batch.get("text", [])
            for text in batch_texts:
                if isinstance(text, str) and text.strip():
                    texts.append(text)
            pbar.update(len(batch_texts))
    if len(texts) < 2:
        raise RuntimeError(f"Expected at least 2 stories from {dataset_name}, got {len(texts)}")
    return texts


def split_train_val(
    texts: list[str], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Deterministically shuffle and split texts into train (90%) and val (10%) lists."""
    indices = list(range(len(texts)))
    random.Random(seed).shuffle(indices)

    val_count = max(1, int(round(len(texts) * val_fraction)))
    train_count = len(texts) - val_count
    if train_count < 1:
        raise ValueError("Dataset too small to produce non-empty train and val splits.")

    train_texts = [texts[i] for i in indices[:train_count]]
    val_texts = [texts[i] for i in indices[train_count:]]
    return train_texts, val_texts


def batch_iterator(texts: list[str], batch_size: int) -> Iterator[list[str]]:
    """Yield slices of `texts` for memory-efficient tokenizer training."""
    for start in range(0, len(texts), batch_size):
        yield texts[start : start + batch_size]


def train_bpe_tokenizer(
    train_texts: list[str],
    vocab_size: int,
    endoftext_token: str,
    pad_token: str,
    batch_size: int,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer with Hugging Face `tokenizers`."""
    if vocab_size > 65535:
        raise ValueError(f"vocab_size ({vocab_size}) exceeds uint16 max (65535)")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[endoftext_token, pad_token],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    print(f"Training byte-level BPE tokenizer (vocab_size={vocab_size})...")
    tokenizer.train_from_iterator(
        batch_iterator(train_texts, batch_size),
        trainer=trainer,
        length=len(train_texts),
    )
    return tokenizer


def write_binary_shard(
    texts: list[str],
    tokenizer: Tokenizer,
    output_path: Path,
    eot_id: int,
    batch_size: int,
    desc: str,
) -> int:
    """Encode texts in batches and stream uint16 token IDs directly to a flat binary file."""
    total_tokens = 0
    with output_path.open("wb") as f:
        for start in tqdm(range(0, len(texts), batch_size), desc=desc):
            chunk = texts[start : start + batch_size]
            encodings = tokenizer.encode_batch(chunk)
            flat_ids: list[int] = []
            for enc in encodings:
                flat_ids.extend(enc.ids)
                flat_ids.append(eot_id)
            arr = np.array(flat_ids, dtype=np.uint16)
            f.write(arr.tobytes())
            total_tokens += len(arr)
    return total_tokens


def main() -> None:
    args = parse_args()
    cfg = SLMConfig()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = output_dir / "tokenizer.json"
    train_bin_path = output_dir / "train.bin"
    val_bin_path = output_dir / "val.bin"

    if args.custom_txt is not None:
        texts = load_custom_texts(
            txt_path=args.custom_txt,
            endoftext_token=cfg.data.endoftext_token,
            max_samples=args.num_samples,
        )
        print(f"Loaded {len(texts):,} documents from {args.custom_txt}")
    else:
        num_samples = args.num_samples if args.num_samples is not None else cfg.data.num_samples
        texts = load_tinystories_texts(
            dataset_name=cfg.data.dataset_name,
            split=cfg.data.dataset_split,
            num_samples=num_samples,
        )
        print(f"Loaded {len(texts):,} stories from {cfg.data.dataset_name}")

    train_texts, val_texts = split_train_val(texts, args.val_fraction, args.seed)
    del texts  # Free reference early to keep RAM usage minimal

    print(f"Split: {len(train_texts):,} train docs | {len(val_texts):,} val docs")

    tokenizer = train_bpe_tokenizer(
        train_texts=train_texts,
        vocab_size=args.vocab_size,
        endoftext_token=cfg.data.endoftext_token,
        pad_token=cfg.data.pad_token,
        batch_size=cfg.data.encode_batch_size,
    )
    tokenizer.save(str(tokenizer_path))

    eot_id = tokenizer.token_to_id(cfg.data.endoftext_token)
    pad_id = tokenizer.token_to_id(cfg.data.pad_token)
    if eot_id is None or pad_id is None:
        raise RuntimeError("Special tokens were not properly registered in tokenizer.")

    actual_vocab = tokenizer.get_vocab_size()
    print(
        f"Saved tokenizer to {tokenizer_path} "
        f"(vocab_size={actual_vocab}, <|endoftext|>={eot_id}, <|pad|>={pad_id})"
    )

    train_tokens = write_binary_shard(
        texts=train_texts,
        tokenizer=tokenizer,
        output_path=train_bin_path,
        eot_id=eot_id,
        batch_size=cfg.data.encode_batch_size,
        desc="Encoding train",
    )
    val_tokens = write_binary_shard(
        texts=val_texts,
        tokenizer=tokenizer,
        output_path=val_bin_path,
        eot_id=eot_id,
        batch_size=cfg.data.encode_batch_size,
        desc="Encoding val",
    )

    train_mb = train_bin_path.stat().st_size / (1024 * 1024)
    val_mb = val_bin_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {train_bin_path}: {train_tokens:,} uint16 tokens ({train_mb:.2f} MB)")
    print(f"Wrote {val_bin_path}: {val_tokens:,} uint16 tokens ({val_mb:.2f} MB)")


if __name__ == "__main__":
    main()
