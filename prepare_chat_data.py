"""Prepare Stage 2 SFT chat datasets with assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from datasets import load_dataset
from tokenizers import Tokenizer
import torch

from config import SLMConfig


def parse_args() -> argparse.Namespace:
    cfg = SLMConfig()
    parser = argparse.ArgumentParser(
        description="Build assistant-masked chat_train.pt and chat_val.pt for SFT."
    )
    parser.add_argument(
        "--persona_path",
        type=Path,
        default=Path("data/persona_seed.jsonl"),
        help="Path to persona seed JSONL (default: data/persona_seed.jsonl).",
    )
    parser.add_argument(
        "--persona_oversample",
        type=int,
        default=5,
        help="Factor to oversample persona training examples (default: 5).",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default="HuggingFaceTB/everyday-conversations-llama3.1-2k",
        help="Optional HF conversational dataset to merge.",
    )
    parser.add_argument(
        "--hf_split",
        type=str,
        default="train_sft",
        help="Split to load from HF conversational dataset (default: train_sft).",
    )
    parser.add_argument(
        "--persona_only",
        action="store_true",
        help="Use only data/persona_seed.jsonl without downloading HF dialogues.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=cfg.data.tokenizer_path,
        help=f"Path to existing BPE tokenizer (default: {cfg.data.tokenizer_path}).",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=cfg.model.max_seq_len,
        help=f"Maximum sequence length (default: {cfg.model.max_seq_len}).",
    )
    parser.add_argument(
        "--val_fraction",
        type=float,
        default=0.1,
        help="Validation split fraction (default: 0.1).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=cfg.data.data_dir,
        help=f"Output directory for chat_train.pt / chat_val.pt (default: {cfg.data.data_dir}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.train.seed,
        help=f"Random seed for deterministic splitting (default: {cfg.train.seed}).",
    )
    return parser.parse_args()


def load_persona_conversations(persona_path: Path) -> list[list[dict[str, str]]]:
    """Load dialogue message lists from a JSONL file."""
    if not persona_path.exists():
        raise FileNotFoundError(f"Persona seed file not found: {persona_path}")
    conversations: list[list[dict[str, str]]] = []
    with persona_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            msgs = item.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError(f"Invalid messages list on line {line_num} of {persona_path}")
            conversations.append(msgs)
    return conversations


def load_hf_conversations(dataset_name: str, split: str) -> list[list[dict[str, str]]]:
    """Load simple English conversations from Hugging Face with graceful offline fallback."""
    print(f"Loading supplemental dialogues from '{dataset_name}' ({split})...")
    try:
        ds = load_dataset(dataset_name, split=split)
    except Exception as exc:
        print(
            f"Warning: Could not load '{dataset_name}' ({exc}). "
            "Falling back to persona_seed.jsonl only."
        )
        return []

    conversations: list[list[dict[str, str]]] = []
    for row in ds:
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            conversations.append(msgs)
    return conversations


def extract_turn_pairs(messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Pair alternating user/assistant turns, ignoring optional leading system prompts."""
    filtered = [
        {
            "role": str(m.get("role", "")).strip().lower(),
            "content": str(m.get("content", "")).strip(),
        }
        for m in messages
        if str(m.get("role", "")).strip().lower() in ("user", "assistant")
        and str(m.get("content", "")).strip()
    ]
    pairs: list[tuple[str, str]] = []
    idx = 0
    while idx + 1 < len(filtered):
        if filtered[idx]["role"] == "user" and filtered[idx + 1]["role"] == "assistant":
            pairs.append((filtered[idx]["content"], filtered[idx + 1]["content"]))
            idx += 2
        else:
            idx += 1
    return pairs


def encode_conversation(
    messages: list[dict[str, str]],
    tokenizer: Tokenizer,
    max_seq_len: int,
    eot_token: str = "<|endoftext|>",
    pad_token: str = "<|pad|>",
) -> tuple[list[int], list[int], int] | None:
    """Format, tokenize, and mask a conversation for causal SFT.

    Format per turn:
        User: <text>\\nAssistant: <text><|endoftext|>\\n

    Returns `(padded_input_ids, padded_labels, raw_len)` or `None` if length > `max_seq_len`.
    Prompt tokens (`User: ...\\nAssistant:`), trailing `\\n`, and `<|pad|>` are masked to `-100`.
    Note: Byte-level BPE fuses the space after `Assistant:` into the first reply token
    (`'Ġ...'`), so `User: ...\\nAssistant:` is masked while `' <reply><|endoftext|>'` is unmasked,
    matching contiguous string tokenization identically.
    """
    eot_id = tokenizer.token_to_id(eot_token)
    pad_id = tokenizer.token_to_id(pad_token)
    if eot_id is None or pad_id is None:
        raise RuntimeError(f"Tokenizer missing required special tokens ({eot_token}, {pad_token}).")

    turns = extract_turn_pairs(messages)
    if not turns:
        return None

    nl_ids = tokenizer.encode("\n").ids
    input_ids: list[int] = []
    labels: list[int] = []

    for user_text, assistant_text in turns:
        prompt_prefix = f"User: {user_text}\nAssistant:"
        reply_body = f" {assistant_text}"

        prefix_ids = tokenizer.encode(prompt_prefix).ids
        reply_ids = tokenizer.encode(reply_body).ids + [eot_id]

        input_ids.extend(prefix_ids)
        labels.extend([-100] * len(prefix_ids))

        input_ids.extend(reply_ids)
        labels.extend(reply_ids)

        input_ids.extend(nl_ids)
        labels.extend([-100] * len(nl_ids))

    raw_len = len(input_ids)
    if raw_len > max_seq_len:
        return None
    if not any(lbl != -100 for lbl in labels):
        return None

    pad_len = max_seq_len - raw_len
    padded_ids = input_ids + [pad_id] * pad_len
    padded_labels = labels + [-100] * pad_len
    return padded_ids, padded_labels, raw_len


def split_examples(
    items: list[tuple[list[int], list[int], int]],
    val_fraction: float,
    seed: int,
) -> tuple[list[tuple[list[int], list[int], int]], list[tuple[list[int], list[int], int]]]:
    """Deterministically split encoded examples into train and val subsets."""
    if not items:
        return [], []
    if len(items) == 1:
        return items, []

    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(round(len(items) * val_fraction)))
    train_count = len(items) - val_count
    train_items = [items[i] for i in indices[:train_count]]
    val_items = [items[i] for i in indices[train_count:]]
    return train_items, val_items


def to_tensor_dict(items: list[tuple[list[int], list[int], int]]) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([item[0] for item in items], dtype=torch.long)
    labels = torch.tensor([item[1] for item in items], dtype=torch.long)
    return {"input_ids": input_ids, "labels": labels}


def main() -> None:
    args = parse_args()
    cfg = SLMConfig()

    if not args.tokenizer.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {args.tokenizer}. Run `prepare_data.py` first."
        )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != cfg.model.vocab_size:
        raise ValueError(
            f"Expected tokenizer vocab_size={cfg.model.vocab_size}, got {tokenizer.get_vocab_size()}"
        )

    persona_raw = load_persona_conversations(args.persona_path)
    persona_encoded: list[tuple[list[int], list[int], int]] = []
    for msgs in persona_raw:
        encoded = encode_conversation(
            messages=msgs,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            eot_token=cfg.data.endoftext_token,
            pad_token=cfg.data.pad_token,
        )
        if encoded is None:
            raise ValueError("A persona_seed.jsonl example exceeded max_seq_len or was invalid.")
        persona_encoded.append(encoded)

    # Split BEFORE oversampling to prevent persona leakage into validation set
    persona_train, persona_val = split_examples(persona_encoded, args.val_fraction, args.seed)
    oversampled_persona_train = persona_train * max(1, args.persona_oversample)

    hf_encoded: list[tuple[list[int], list[int], int]] = []
    hf_total_raw = 0
    if not args.persona_only:
        hf_raw = load_hf_conversations(args.hf_dataset, args.hf_split)
        hf_total_raw = len(hf_raw)
        for msgs in hf_raw:
            encoded = encode_conversation(
                messages=msgs,
                tokenizer=tokenizer,
                max_seq_len=args.max_seq_len,
                eot_token=cfg.data.endoftext_token,
                pad_token=cfg.data.pad_token,
            )
            if encoded is not None:
                hf_encoded.append(encoded)

    hf_train, hf_val = split_examples(hf_encoded, args.val_fraction, args.seed + 1)

    train_items = oversampled_persona_train + hf_train
    val_items = persona_val + hf_val
    random.Random(args.seed).shuffle(train_items)

    if not train_items or not val_items:
        raise RuntimeError("Need non-empty train and val splits for SFT.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_out = output_dir / "chat_train.pt"
    val_out = output_dir / "chat_val.pt"

    train_dict = to_tensor_dict(train_items)
    val_dict = to_tensor_dict(val_items)
    torch.save(train_dict, train_out)
    torch.save(val_dict, val_out)

    all_lengths = [item[2] for item in (persona_encoded + hf_encoded)]
    persona_max_len = max(item[2] for item in persona_encoded)
    unmasked_tokens = int((train_dict["labels"][:, 1:] != -100).sum().item())
    total_tokens = int(train_dict["labels"][:, 1:].numel())

    print(
        f"Persona examples: {len(persona_encoded)} total "
        f"(max_len={persona_max_len}/{args.max_seq_len} tokens) -> "
        f"{len(persona_train)} train (x{args.persona_oversample} = {len(oversampled_persona_train)}) "
        f"| {len(persona_val)} val"
    )
    if not args.persona_only:
        print(
            f"HF dialogues: {len(hf_encoded)}/{hf_total_raw} kept (<= {args.max_seq_len} tokens) -> "
            f"{len(hf_train)} train | {len(hf_val)} val"
        )
    print(
        f"Saved {train_out}: {len(train_items)} examples {tuple(train_dict['input_ids'].shape)} | "
        f"Saved {val_out}: {len(val_items)} examples {tuple(val_dict['input_ids'].shape)}"
    )
    print(
        f"Length stats (unpadded): min={min(all_lengths)}, avg={sum(all_lengths)/len(all_lengths):.1f}, "
        f"max={max(all_lengths)} | Assistant-only target ratio: "
        f"{100.0 * unmasked_tokens / max(1, total_tokens):.1f}%"
    )


if __name__ == "__main__":
    main()
