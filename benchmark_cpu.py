"""Controlled CPU throughput benchmark sweeps for Ryzen 5 2400G."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch
import torch.nn as nn

from config import SLMConfig
from model import SmallLanguageModel
from train import (
    MemmapTokenDataset,
    configure_cpu_runtime,
    configure_optimizer,
    get_cosine_lr,
    get_ram_usage_mb,
    set_seed,
)

WORKSPACE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CPU training throughput sweeps.")
    parser.add_argument("--run-case", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--norm",
        type=str,
        choices=["custom", "torch"],
        default="custom",
    )
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--timed_steps", type=int, default=12)
    return parser.parse_args()


def run_single_case(args: argparse.Namespace) -> dict:
    """Execute 1 isolated benchmark trial (warmup + timed steps) and return metrics."""
    cfg = SLMConfig()
    cfg.model.use_torch_rmsnorm = args.norm == "torch"
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum_steps = args.grad_accum_steps

    set_seed(cfg.train.seed)
    device = torch.device("cpu")
    actual_threads = configure_cpu_runtime(args.threads)
    process = psutil.Process(os.getpid())

    model = SmallLanguageModel(cfg.model).to(device)
    optimizer = configure_optimizer(
        model=model,
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        beta1=cfg.train.beta1,
        beta2=cfg.train.beta2,
        device=device,
    )
    train_ds = MemmapTokenDataset(
        WORKSPACE / cfg.data.train_bin_path,
        cfg.model.max_seq_len,
        cfg.train.preload_ram_max_mb,
    )
    gen = torch.Generator().manual_seed(cfg.train.seed)
    tokens_per_step = args.batch_size * args.grad_accum_steps * cfg.model.max_seq_len

    model.train()
    total_steps = args.warmup_steps + args.timed_steps
    t_start = 0.0
    timed_tokens = 0
    peak_ram_mb = 0.0

    for step in range(total_steps):
        if step == args.warmup_steps:
            t_start = time.perf_counter()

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
        for _ in range(args.grad_accum_steps):
            x, y = train_ds.sample_batch(args.batch_size, gen, device)
            _, loss = model(x, y)
            assert loss is not None
            (loss / args.grad_accum_steps).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()

        if step >= args.warmup_steps:
            timed_tokens += tokens_per_step

        _, peak_wset = get_ram_usage_mb(process)
        peak_ram_mb = max(peak_ram_mb, peak_wset)

    elapsed = time.perf_counter() - t_start
    rss_mb, final_peak = get_ram_usage_mb(process)
    peak_ram_mb = max(peak_ram_mb, final_peak)

    return {
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "threads": actual_threads,
        "norm": args.norm,
        "elapsed_sec": round(elapsed, 2),
        "tok_per_sec": round(timed_tokens / elapsed, 1),
        "rss_mb": round(rss_mb, 1),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "params": model.count_parameters(trainable_only=True),
    }


def invoke_subprocess_case(
    batch_size: int,
    grad_accum_steps: int,
    threads: int,
    norm: str,
    warmup_steps: int,
    timed_steps: int,
) -> dict:
    """Launch a clean subprocess with explicit OpenMP/MKL pinning for accurate timing."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env.setdefault("OMP_PLACES", "cores")
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("KMP_BLOCKTIME", "1")
    if threads > (psutil.cpu_count(logical=False) or 4):
        # Allow SMT threads when sweeping logical core count
        env["OMP_PLACES"] = "threads"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-case",
        "--batch_size",
        str(batch_size),
        "--grad_accum_steps",
        str(grad_accum_steps),
        "--threads",
        str(threads),
        "--norm",
        norm,
        "--warmup_steps",
        str(warmup_steps),
        "--timed_steps",
        str(timed_steps),
    ]
    proc = subprocess.run(cmd, cwd=WORKSPACE, env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def print_result(label: str, res: dict) -> None:
    print(
        f"{label:<36} | bs={res['batch_size']:2d} ga={res['grad_accum_steps']:2d} "
        f"threads={res['threads']} norm={res['norm']:<6} | "
        f"{res['tok_per_sec']:7.1f} tok/s | {res['elapsed_sec']:5.2f}s | "
        f"peak_ram={res['peak_ram_mb']:6.1f} MB"
    )


def main() -> None:
    args = parse_args()
    if args.run_case:
        print(json.dumps(run_single_case(args)))
        return

    print(
        "Running Ryzen 5 2400G CPU Sweeps "
        f"(warmup={args.warmup_steps}, timed={args.timed_steps}, effective_batch=32)"
    )
    print("-" * 100)

    # Sweep A: Micro-batch vs. L3 cache at 4 physical cores
    sweep_a_configs = [(4, 8), (8, 4), (16, 2), (32, 1)]
    sweep_a_results: list[dict] = []
    for bs, ga in sweep_a_configs:
        res = invoke_subprocess_case(bs, ga, threads=4, norm="custom", warmup_steps=args.warmup_steps, timed_steps=args.timed_steps)
        sweep_a_results.append(res)
        print_result(f"Sweep A (bs={bs}, ga={ga})", res)

    winner_a = max(sweep_a_results, key=lambda r: r["tok_per_sec"])
    win_bs = winner_a["batch_size"]
    win_ga = winner_a["grad_accum_steps"]
    print(f"-> Sweep A Winner: batch_size={win_bs}, grad_accum_steps={win_ga} ({winner_a['tok_per_sec']:.1f} tok/s)\n")

    # Sweep B: 4 physical cores vs 8 SMT threads on winning micro-batch
    res_4t = winner_a
    print_result("Sweep B (4 physical threads)", res_4t)
    res_8t = invoke_subprocess_case(win_bs, win_ga, threads=8, norm="custom", warmup_steps=args.warmup_steps, timed_steps=args.timed_steps)
    print_result("Sweep B (8 SMT threads)", res_8t)

    winner_b = res_4t if res_4t["tok_per_sec"] >= res_8t["tok_per_sec"] else res_8t
    win_threads = winner_b["threads"]
    print(f"-> Sweep B Winner: threads={win_threads} ({winner_b['tok_per_sec']:.1f} tok/s)\n")

    # Sweep C: Custom float32 RMSNorm vs torch.nn.RMSNorm
    res_custom_norm = winner_b
    print_result("Sweep C (custom RMSNorm)", res_custom_norm)
    if hasattr(nn, "RMSNorm"):
        res_torch_norm = invoke_subprocess_case(
            win_bs, win_ga, threads=win_threads, norm="torch", warmup_steps=args.warmup_steps, timed_steps=args.timed_steps
        )
        print_result("Sweep C (torch.nn.RMSNorm)", res_torch_norm)
        winner_c = res_custom_norm if res_custom_norm["tok_per_sec"] >= res_torch_norm["tok_per_sec"] else res_torch_norm
    else:
        print("torch.nn.RMSNorm not available in this PyTorch build; keeping custom RMSNorm.")
        winner_c = res_custom_norm

    print("-" * 100)
    print(
        f"OVERALL WINNER: batch_size={winner_c['batch_size']}, "
        f"grad_accum_steps={winner_c['grad_accum_steps']}, "
        f"threads={winner_c['threads']}, norm={winner_c['norm']} -> "
        f"{winner_c['tok_per_sec']:.1f} tok/s (peak_ram={winner_c['peak_ram_mb']:.1f} MB)"
    )


if __name__ == "__main__":
    main()
