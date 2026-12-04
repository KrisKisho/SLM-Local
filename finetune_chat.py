"""Stage 2 Supervised Fine-Tuning (SFT) for conversational persona alignment."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import math
import os
from pathlib import Path
import random
import time

import psutil
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from config import SLMConfig
from model import SmallLanguageModel
from train import (
    configure_cpu_runtime,
    configure_optimizer,
    get_cosine_lr,
    get_ram_usage_mb,
    save_checkpoint,
    select_device,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune the pretrained SLM on assistant-masked chat data."
    )
    parser.add_argument(
        "--base_checkpoint",
        type=Path,
        default=Path("checkpoints/best.pt"),
        help="Pretrained checkpoint to load model weights from (default: checkpoints/best.pt).",
    )
    parser.add_argument(
        "--train_data",
        type=Path,
        default=Path("data/chat_train.pt"),
        help="Path to prepared SFT train tensor file (default: data/chat_train.pt).",
    )
    parser.add_argument(
        "--val_data",
        type=Path,
        default=Path("data/chat_val.pt"),
        help="Path to prepared SFT val tensor file (default: data/chat_val.pt).",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory for chat_best.pt and chat_latest.pt (default: checkpoints).",
    )
    parser.add_argument(
        "--metrics_path",
        type=Path,
        default=Path("logs/chat_metrics.csv"),
        help="CSV path for logging SFT metrics (default: logs/chat_metrics.csv).",
    )
    parser.add_argument("--epochs", type=int, default=5, help="SFT epochs (default: 5).")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Peak SFT learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-5,
        help="Minimum cosine decay learning rate (default: 1e-5).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.05,
        help="AdamW weight decay (default: 0.05).",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="Gradient norm clip threshold (default: 1.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--num_threads",
        type=int,
        default=0,
        help="CPU intra-op threads; 0 uses all logical CPU cores (default: 0).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizer.json"),
        help="Tokenizer path for resolving <|pad|> ID (default: data/tokenizer.json).",
    )
    return parser.parse_args()


def load_chat_tensors(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(
            f"Chat dataset not found: {path}. Run `python prepare_chat_data.py` first."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload["input_ids"], payload["labels"]


def resolve_pad_id(tokenizer_path: Path, pad_token: str) -> int:
    if tokenizer_path.exists():
        tok = Tokenizer.from_file(str(tokenizer_path))
        pad_id = tok.token_to_id(pad_token)
        if pad_id is not None:
            return int(pad_id)
    return 1


def trim_batch_padding(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice away trailing all-pad columns so causal attention skips wasted FLOPs."""
    non_pad_cols = (input_ids != pad_id).any(dim=0)
    if non_pad_cols.any():
        max_len = int(non_pad_cols.nonzero(as_tuple=False)[-1].item()) + 1
        max_len = max(2, max_len)
        return input_ids[:, :max_len].contiguous(), labels[:, :max_len].contiguous()
    return input_ids, labels


def build_bucketed_batches(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    pad_id: int,
    seed: int,
    epoch: int,
    shuffle: bool,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Group similar-length examples to minimize padding while preserving epoch randomness."""
    lengths = (input_ids != pad_id).sum(dim=1)
    if shuffle:
        gen = torch.Generator().manual_seed(seed + epoch)
        jitter = torch.randint(0, 16, (len(lengths),), generator=gen)
        order = torch.argsort(lengths + jitter)
    else:
        order = torch.argsort(lengths)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        bx, by = trim_batch_padding(input_ids[idx], labels[idx], pad_id)
        batches.append((bx, by))

    if shuffle:
        random.Random(seed + epoch).shuffle(batches)
    return batches


def compute_sft_loss(
    model: SmallLanguageModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    amp_ctx,
) -> torch.Tensor:
    """Compute causal next-token cross-entropy loss with -100 prompt/pad masking."""
    with amp_ctx:
        logits, _ = model(input_ids)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )


@torch.no_grad()
def evaluate_sft_loss(
    model: SmallLanguageModel,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx,
) -> float:
    """Evaluate average assistant-masked SFT loss across validation batches."""
    model.eval()
    total_loss = 0.0
    total_valid_tokens = 0
    non_blocking = device.type == "cuda"

    for input_ids, labels in val_batches:
        input_ids = input_ids.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        valid_tokens = int((labels[:, 1:] != -100).sum().item())
        if valid_tokens == 0:
            continue
        loss = compute_sft_loss(model, input_ids, labels, amp_ctx)
        total_loss += loss.item() * valid_tokens
        total_valid_tokens += valid_tokens

    model.train()
    if total_valid_tokens == 0:
        raise RuntimeError("Validation set contains zero unmasked assistant tokens.")
    return total_loss / total_valid_tokens


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = select_device("auto")
    cpu_threads = configure_cpu_runtime(args.num_threads) if device.type == "cpu" else 0
    process = psutil.Process(os.getpid())

    if not args.base_checkpoint.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {args.base_checkpoint}")

    base_payload = torch.load(args.base_checkpoint, map_location=device, weights_only=True)
    cfg = (
        SLMConfig.from_dict(base_payload["config"])
        if "config" in base_payload
        else SLMConfig()
    )
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum_steps = args.grad_accum_steps
    cfg.train.learning_rate = args.learning_rate
    cfg.train.min_lr = args.min_lr
    cfg.train.weight_decay = args.weight_decay
    cfg.train.grad_clip = args.grad_clip
    cfg.train.checkpoint_dir = Path(args.checkpoint_dir)
    cfg.train.seed = args.seed

    model = SmallLanguageModel(cfg.model).to(device)
    model.load_state_dict(base_payload["model_state_dict"])

    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext()

    train_x, train_y = load_chat_tensors(args.train_data)
    val_x, val_y = load_chat_tensors(args.val_data)
    pad_id = resolve_pad_id(args.tokenizer, cfg.data.pad_token)

    val_batches = build_bucketed_batches(
        val_x, val_y, batch_size=args.batch_size, pad_id=pad_id, seed=args.seed, epoch=0, shuffle=False
    )

    num_micro_batches = math.ceil(len(train_x) / args.batch_size)
    steps_per_epoch = max(1, math.ceil(num_micro_batches / args.grad_accum_steps))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    cfg.train.max_steps = total_opt_steps

    optimizer = configure_optimizer(
        model=model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta1=0.9,
        beta2=0.95,
        device=device,
    )

    thread_msg = f" (threads={cpu_threads})" if device.type == "cpu" else ""
    print(
        f"SFT Base: {args.base_checkpoint} | Device: {device}{thread_msg} | "
        f"Train examples: {len(train_x)} | Val examples: {len(val_x)}"
    )
    print(
        f"Epochs: {args.epochs} | Effective batch: {args.batch_size * args.grad_accum_steps} | "
        f"Total optimizer steps: {total_opt_steps} | Peak LR: {args.learning_rate:.1e}"
    )
    model.print_parameter_summary()

    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    chat_best_path = Path(args.checkpoint_dir) / "chat_best.pt"
    chat_latest_path = Path(args.checkpoint_dir) / "chat_latest.pt"

    start_time = time.perf_counter()
    peak_ram_mb = 0.0

    init_val_loss = evaluate_sft_loss(model, val_batches, device, amp_ctx)
    rss_mb, peak_wset_mb = get_ram_usage_mb(process)
    peak_ram_mb = max(peak_ram_mb, peak_wset_mb)
    best_val_loss = init_val_loss

    print(
        f"epoch 0/{args.epochs} | step    0 | train_loss:    N/A | "
        f"val_loss: {init_val_loss:7.4f} | lr: 0.00e+00 | "
        f"elapsed: {time.perf_counter() - start_time:5.1f}s | ram: {rss_mb:5.1f} MB"
    )

    csv_rows: list[list[object]] = [
        [0, 0, "", f"{init_val_loss:.6f}", "0.0", f"{time.perf_counter() - start_time:.2f}", f"{rss_mb:.2f}"]
    ]

    opt_step = 0
    non_blocking = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_valid_tokens = 0
        optimizer.zero_grad(set_to_none=True)

        micro_batches = build_bucketed_batches(
            train_x, train_y, batch_size=args.batch_size, pad_id=pad_id, seed=args.seed, epoch=epoch, shuffle=True
        )
        total_micro = len(micro_batches)
        accum_counter = 0

        for idx, (input_ids, labels) in enumerate(micro_batches):
            if accum_counter == 0:
                remaining = total_micro - idx
                window_accum = min(args.grad_accum_steps, remaining)
                lr = get_cosine_lr(
                    step=opt_step,
                    max_steps=total_opt_steps,
                    max_lr=args.learning_rate,
                    min_lr=args.min_lr,
                    warmup_ratio=0.1,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

            input_ids = input_ids.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            valid_tokens = int((labels[:, 1:] != -100).sum().item())

            if valid_tokens > 0:
                loss = compute_sft_loss(model, input_ids, labels, amp_ctx)
                (loss / window_accum).backward()
                epoch_loss_sum += loss.item() * valid_tokens
                epoch_valid_tokens += valid_tokens

            accum_counter += 1
            if accum_counter == window_accum:
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_counter = 0

        train_loss = epoch_loss_sum / max(1, epoch_valid_tokens)
        val_loss = evaluate_sft_loss(model, val_batches, device, amp_ctx)
        rss_mb, peak_wset_mb = get_ram_usage_mb(process)
        peak_ram_mb = max(peak_ram_mb, peak_wset_mb)
        elapsed = time.perf_counter() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"epoch {epoch}/{args.epochs} | step {opt_step:4d} | train_loss: {train_loss:7.4f} | "
            f"val_loss: {val_loss:7.4f} | lr: {current_lr:.2e} | "
            f"elapsed: {elapsed:5.1f}s | ram: {rss_mb:5.1f} MB"
        )
        csv_rows.append(
            [
                epoch,
                opt_step,
                f"{train_loss:.6f}",
                f"{val_loss:.6f}",
                f"{current_lr:.8e}",
                f"{elapsed:.2f}",
                f"{rss_mb:.2f}",
            ]
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=chat_best_path,
                model=model,
                optimizer=optimizer,
                step=opt_step,
                best_val_loss=best_val_loss,
                cfg=cfg,
            )

        save_checkpoint(
            path=chat_latest_path,
            model=model,
            optimizer=optimizer,
            step=opt_step,
            best_val_loss=best_val_loss,
            cfg=cfg,
        )

    # Ensure chat_best.pt exists even if val loss did not beat epoch 0
    if not chat_best_path.exists() and chat_latest_path.exists():
        save_checkpoint(
            path=chat_best_path,
            model=model,
            optimizer=optimizer,
            step=opt_step,
            best_val_loss=best_val_loss,
            cfg=cfg,
        )

    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "step", "train_loss", "val_loss", "lr", "elapsed_sec", "ram_mb"])
        writer.writerows(csv_rows)

    total_elapsed = time.perf_counter() - start_time
    print(
        f"\nSFT complete in {total_elapsed:.1f}s | Best val_loss: {best_val_loss:.4f} | "
        f"Peak RAM: {peak_ram_mb:.1f} MB ({peak_ram_mb / 1024:.2f} GB)"
    )
    print(f"Saved: {chat_best_path}, {chat_latest_path}, {metrics_path}")


if __name__ == "__main__":
    main()
