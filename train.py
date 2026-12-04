"""Train the Small Language Model (SLM) with memory-mapped uint16 shards."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from config import SLMConfig
from model import SmallLanguageModel


class MemmapTokenDataset(Dataset):
    """Token dataset backed by np.memmap with automatic RAM preloading within budget."""

    def __init__(
        self,
        bin_path: Path,
        seq_len: int,
        preload_ram_max_mb: float = 2048.0,
    ) -> None:
        if not bin_path.exists():
            raise FileNotFoundError(
                f"Binary token shard not found: {bin_path}. Run `python prepare_data.py` first."
            )
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        mm = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = len(mm)
        if self.num_tokens <= seq_len:
            raise ValueError(
                f"Shard {bin_path} has {self.num_tokens} tokens, which must exceed max_seq_len ({seq_len})."
            )

        max_id = int(mm.max())
        if max_id <= 32767:
            cache_dtype = np.int16
            elem_bytes = 2
        else:
            cache_dtype = np.int32
            elem_bytes = 4

        required_mb = (self.num_tokens * elem_bytes) / (1024 * 1024)
        self.ram_tokens: torch.Tensor | None = None
        self.data: np.memmap | None = None
        if required_mb <= preload_ram_max_mb:
            # Copy uint16 memmap into compact int16/int32 RAM tensor (4x smaller than int64)
            self.ram_tokens = torch.from_numpy(np.array(mm, dtype=cache_dtype))
            del mm
        else:
            self.data = mm
        self._offsets = torch.arange(seq_len + 1, dtype=torch.long)

    def __len__(self) -> int:
        return self.num_tokens - self.seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ram_tokens is not None:
            seq = self.ram_tokens[idx : idx + self.seq_len + 1].to(torch.long)
            return seq[:-1].contiguous(), seq[1:].contiguous()
        assert self.data is not None
        x = torch.from_numpy(self.data[idx : idx + self.seq_len].astype(np.int64))
        y = torch.from_numpy(self.data[idx + 1 : idx + 1 + self.seq_len].astype(np.int64))
        return x, y

    def sample_batch(
        self,
        batch_size: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batch sampling directly from compact RAM-preloaded tokens."""
        assert self.ram_tokens is not None
        starts = torch.randint(0, len(self), (batch_size,), generator=generator)
        seqs = self.ram_tokens[starts.unsqueeze(1) + self._offsets.unsqueeze(0)].to(torch.long)
        x = seqs[:, :-1].contiguous()
        y = seqs[:, 1:].contiguous()
        non_blocking = device.type == "cuda"
        return x.to(device, non_blocking=non_blocking), y.to(device, non_blocking=non_blocking)


def parse_args() -> argparse.Namespace:
    cfg = SLMConfig()
    parser = argparse.ArgumentParser(description="Train the Llama-style Small Language Model.")
    parser.add_argument(
        "--max_steps",
        type=int,
        default=cfg.train.max_steps,
        help=f"Maximum optimizer steps (default: {cfg.train.max_steps}).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=cfg.train.batch_size,
        help=f"Micro-batch size per forward pass (default: {cfg.train.batch_size}).",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=cfg.train.grad_accum_steps,
        help=f"Gradient accumulation steps (default: {cfg.train.grad_accum_steps}).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=cfg.train.learning_rate,
        help=f"Peak learning rate (default: {cfg.train.learning_rate}).",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=cfg.train.log_interval,
        help=f"Log train metrics to console every N steps (default: {cfg.train.log_interval}).",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=cfg.train.eval_interval,
        help=f"Evaluate val loss and save checkpoints every N steps (default: {cfg.train.eval_interval}).",
    )
    parser.add_argument(
        "--eval_iters",
        type=int,
        default=cfg.train.eval_iters,
        help=f"Validation batches per evaluation (default: {cfg.train.eval_iters}).",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=cfg.data.data_dir,
        help=f"Directory containing train.bin and val.bin (default: {cfg.data.data_dir}).",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=cfg.train.checkpoint_dir,
        help=f"Directory to save checkpoints (default: {cfg.train.checkpoint_dir}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoints/latest.pt.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.train.seed,
        help=f"Random seed (default: {cfg.train.seed}).",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=cfg.train.num_threads,
        help="CPU intra-op threads; 0 uses winning logical thread count (default: 0).",
    )
    return parser.parse_args()


def configure_cpu_runtime(num_threads: int = 0) -> int:
    """Configure PyTorch CPU threads (8 SMT threads won Ryzen 5 2400G Sweep B)."""
    threads = num_threads if num_threads > 0 else (os.cpu_count() or 8)
    torch.set_num_threads(threads)
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_flush_denormal(True)
    return threads


def select_device(device_pref: str = "auto") -> torch.device:
    """Auto-detect CUDA if available; otherwise default to CPU."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_ram_usage_mb(process: psutil.Process) -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using psutil."""
    mem = process.memory_info()
    rss_mb = mem.rss / (1024 * 1024)
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    peak_mb = max(rss_mb, peak_bytes / (1024 * 1024))
    return rss_mb, peak_mb


def get_cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_ratio: float,
) -> float:
    """Compute learning rate with linear warmup followed by cosine decay."""
    warmup_steps = max(1, int(max_steps * warmup_ratio))
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(
    model: SmallLanguageModel,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW optimizer with weight decay applied only to >=2D parameters."""
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=(beta1, beta2),
        fused=use_fused,
    )


@torch.inference_mode()
def evaluate_val_loss(
    model: SmallLanguageModel,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_iters: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    amp_ctx,
) -> float:
    """Compute deterministic validation loss over `eval_iters` batches."""
    model.eval()
    val_gen = torch.Generator().manual_seed(seed + 1)
    losses: list[float] = []

    if val_ds.ram_tokens is not None:
        for _ in range(eval_iters):
            x, y = val_ds.sample_batch(batch_size, val_gen, device)
            with amp_ctx:
                _, loss = model(x, y)
            if loss is not None:
                losses.append(loss.item())
    else:
        val_sampler = RandomSampler(
            val_ds,
            replacement=True,
            num_samples=eval_iters * batch_size,
            generator=val_gen,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        for x, y in val_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            with amp_ctx:
                _, loss = model(x, y)
            if loss is not None:
                losses.append(loss.item())

    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    path: Path,
    model: SmallLanguageModel,
    optimizer: torch.optim.AdamW,
    step: int,
    best_val_loss: float,
    cfg: SLMConfig,
) -> None:
    """Atomically save model, optimizer, training progress, and config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "best_val_loss": float(best_val_loss),
        "config": cfg.to_dict(),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def build_train_loader(
    train_ds: MemmapTokenDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> DataLoader:
    """Create a Windows-safe (num_workers=0) DataLoader with O(1) sampler memory."""
    sampler_len = min(len(train_ds), 200_000)
    sampler = RandomSampler(
        train_ds,
        replacement=True,
        num_samples=sampler_len,
        generator=torch.Generator().manual_seed(seed),
    )
    return DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )


def main() -> None:
    args = parse_args()
    cfg = SLMConfig()

    cfg.data.data_dir = Path(args.data_dir)
    cfg.data.train_bin_path = cfg.data.data_dir / "train.bin"
    cfg.data.val_bin_path = cfg.data.data_dir / "val.bin"
    cfg.data.tokenizer_path = cfg.data.data_dir / "tokenizer.json"

    cfg.train.max_steps = args.max_steps
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum_steps = args.grad_accum_steps
    cfg.train.learning_rate = args.learning_rate
    cfg.train.min_lr = args.learning_rate * 0.1
    cfg.train.eval_interval = args.eval_interval
    cfg.train.log_interval = args.log_interval
    cfg.train.eval_iters = args.eval_iters
    cfg.train.checkpoint_dir = Path(args.checkpoint_dir)
    cfg.train.seed = args.seed
    cfg.train.num_threads = args.num_threads

    set_seed(cfg.train.seed)
    device = select_device(cfg.train.device)
    cpu_threads = configure_cpu_runtime(cfg.train.num_threads) if device.type == "cpu" else 0
    process = psutil.Process(os.getpid())

    # Note: torch.compile() is intentionally NOT used on Windows CPU
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext()

    latest_ckpt_path = cfg.train.checkpoint_dir / "latest.pt"
    best_ckpt_path = cfg.train.checkpoint_dir / "best.pt"

    start_step = 0
    best_val_loss = float("inf")
    resume_payload = None

    if args.resume:
        if not latest_ckpt_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found at {latest_ckpt_path}"
            )
        print(f"Resuming from checkpoint: {latest_ckpt_path}")
        resume_payload = torch.load(latest_ckpt_path, map_location=device, weights_only=True)
        saved_cfg = SLMConfig.from_dict(resume_payload["config"])
        cfg.model = saved_cfg.model
        start_step = int(resume_payload["step"])
        best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))
        if cfg.train.max_steps != saved_cfg.train.max_steps:
            print(
                f"Warning: --max_steps ({cfg.train.max_steps}) differs from checkpoint's original "
                f"max_steps ({saved_cfg.train.max_steps}); cosine LR schedule will jump."
            )

    model = SmallLanguageModel(cfg.model).to(device)
    optimizer = configure_optimizer(
        model=model,
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        beta1=cfg.train.beta1,
        beta2=cfg.train.beta2,
        device=device,
    )

    if resume_payload is not None:
        model.load_state_dict(resume_payload["model_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])

    thread_msg = f" (threads={cpu_threads})" if device.type == "cpu" else ""
    print(
        f"Device: {device}{thread_msg} | "
        f"Effective batch size: {cfg.train.batch_size * cfg.train.grad_accum_steps}"
    )
    model.print_parameter_summary()

    train_ds = MemmapTokenDataset(
        cfg.data.train_bin_path, cfg.model.max_seq_len, cfg.train.preload_ram_max_mb
    )
    val_ds = MemmapTokenDataset(
        cfg.data.val_bin_path, cfg.model.max_seq_len, cfg.train.preload_ram_max_mb
    )
    storage_mode = "RAM tensor cache" if train_ds.ram_tokens is not None else "memmap DataLoader"
    print(
        f"Loaded shards ({storage_mode}) -> train: {train_ds.num_tokens:,} tokens | "
        f"val: {val_ds.num_tokens:,} tokens"
    )

    if start_step >= cfg.train.max_steps:
        print(
            f"Checkpoint already at step {start_step} >= max_steps ({cfg.train.max_steps}). Nothing to run."
        )
        return

    if train_ds.ram_tokens is not None:
        train_gen = torch.Generator().manual_seed(cfg.train.seed + start_step)

        def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
            return train_ds.sample_batch(cfg.train.batch_size, train_gen, device)
    else:
        train_loader = build_train_loader(
            train_ds=train_ds,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            seed=cfg.train.seed + start_step,
            device=device,
        )
        train_iter = iter(train_loader)

        def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal train_iter
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            non_blocking = device.type == "cuda"
            return x.to(device, non_blocking=non_blocking), y.to(device, non_blocking=non_blocking)

    tokens_per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.model.max_seq_len
    start_time = time.perf_counter()
    peak_ram_mb = 0.0

    # Baseline check before optimization steps (verifies initial ~ln(vocab_size) loss)
    init_val_loss = evaluate_val_loss(
        model=model,
        val_ds=val_ds,
        batch_size=cfg.train.batch_size,
        eval_iters=cfg.train.eval_iters,
        num_workers=cfg.train.num_workers,
        seed=cfg.train.seed,
        device=device,
        amp_ctx=amp_ctx,
    )
    rss_mb, peak_wset_mb = get_ram_usage_mb(process)
    peak_ram_mb = max(peak_ram_mb, peak_wset_mb)
    print(
        f"step {start_step:4d} | train_loss:    N/A | val_loss: {init_val_loss:7.4f} | "
        f"lr: 0.00e+00 | tok/s:      0 | elapsed: {time.perf_counter() - start_time:6.1f}s | "
        f"ram: {rss_mb:6.1f} MB"
    )
    if not args.resume and init_val_loss < best_val_loss:
        best_val_loss = init_val_loss

    model.train()
    window_start = time.perf_counter()
    window_tokens = 0
    window_loss_sum = 0.0
    window_steps = 0

    for step in range(start_step, cfg.train.max_steps):
        lr = get_cosine_lr(
            step=step,
            max_steps=cfg.train.max_steps,
            max_lr=cfg.train.learning_rate,
            min_lr=cfg.train.min_lr,
            warmup_ratio=cfg.train.warmup_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.train.grad_accum_steps):
            x, y = next_batch()
            with amp_ctx:
                _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Model returned None loss during training.")
            scaled_loss = loss / cfg.train.grad_accum_steps
            scaled_loss.backward()
            step_loss += scaled_loss.item()

        if cfg.train.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)

        optimizer.step()

        completed_step = step + 1
        window_tokens += tokens_per_step
        window_loss_sum += step_loss
        window_steps += 1

        should_eval = (
            completed_step % cfg.train.eval_interval == 0
            or completed_step == cfg.train.max_steps
        )
        should_log = (
            completed_step % cfg.train.log_interval == 0
            or should_eval
        )
        if should_log:
            train_dt = max(1e-6, time.perf_counter() - window_start)
            tok_per_sec = window_tokens / train_dt
            avg_train_loss = window_loss_sum / max(1, window_steps)

            if should_eval:
                val_loss = evaluate_val_loss(
                    model=model,
                    val_ds=val_ds,
                    batch_size=cfg.train.batch_size,
                    eval_iters=cfg.train.eval_iters,
                    num_workers=cfg.train.num_workers,
                    seed=cfg.train.seed,
                    device=device,
                    amp_ctx=amp_ctx,
                )
                val_str = f"{val_loss:7.4f}"
            else:
                val_loss = None
                val_str = "    ---"

            rss_mb, peak_wset_mb = get_ram_usage_mb(process)
            peak_ram_mb = max(peak_ram_mb, peak_wset_mb)
            elapsed = time.perf_counter() - start_time

            print(
                f"step {completed_step:4d} | train_loss: {avg_train_loss:7.4f} | "
                f"val_loss: {val_str} | lr: {lr:.2e} | tok/s: {tok_per_sec:6.0f} | "
                f"elapsed: {elapsed:6.1f}s | ram: {rss_mb:6.1f} MB"
            )

            if val_loss is not None:
                is_new_best = val_loss < best_val_loss
                if is_new_best:
                    best_val_loss = val_loss

                save_checkpoint(
                    path=latest_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    step=completed_step,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                )

                if is_new_best:
                    tmp_best = best_ckpt_path.with_suffix(".pt.tmp")
                    shutil.copy2(latest_ckpt_path, tmp_best)
                    os.replace(tmp_best, best_ckpt_path)

            window_start = time.perf_counter()
            window_tokens = 0
            window_loss_sum = 0.0
            window_steps = 0

    total_elapsed = time.perf_counter() - start_time
    _, final_peak_mb = get_ram_usage_mb(process)
    peak_ram_mb = max(peak_ram_mb, final_peak_mb)
    print(
        f"\nTraining complete in {total_elapsed:.1f}s | Best val_loss: {best_val_loss:.4f} | "
        f"Peak RAM: {peak_ram_mb:.1f} MB ({peak_ram_mb / 1024:.2f} GB)"
    )
    print(f"Checkpoints saved to: {latest_ckpt_path} and {best_ckpt_path}")


if __name__ == "__main__":
    main()
