"""Interactive terminal chat CLI for the SFT-tuned Small Language Model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from generate import load_model_and_tokenizer, sample_next_token


STOP_MARKER = "\nUser:"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive terminal chat with your local SLM.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/chat_best.pt"),
        help="Path to SFT checkpoint (default: checkpoints/chat_best.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizer.json"),
        help="Path to tokenizer JSON (default: data/tokenizer.json).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=80,
        help="Maximum assistant tokens per turn (default: 80).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature; 0 uses greedy decoding (default: 0.7).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=30,
        help="Top-k sampling cutoff (default: 30).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p nucleus sampling threshold (default: 0.9).",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.15,
        help="Repetition penalty > 1.0 discourages loops (default: 1.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling.",
    )
    return parser.parse_args()


def resolve_chat_checkpoint(requested: Path) -> Path:
    if requested.exists():
        return requested
    fallback = Path("checkpoints/chat_latest.pt")
    if requested == Path("checkpoints/chat_best.pt") and fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Chat checkpoint not found: {requested}. Run `python finetune_chat.py` first."
    )


def format_chat_prompt(
    history: list[tuple[str, str]],
    user_input: str,
    eot_token: str,
) -> str:
    """Format rolling conversation history ending with `\\nAssistant: `."""
    chunks = [
        f"User: {u}\nAssistant: {a}{eot_token}\n"
        for u, a in history
    ]
    chunks.append(f"User: {user_input}\nAssistant: ")
    return "".join(chunks)


def build_prompt_ids_within_budget(
    history: list[tuple[str, str]],
    user_input: str,
    tokenizer,
    max_seq_len: int,
    max_new_tokens: int,
    eot_token: str,
) -> list[int]:
    """Encode prompt while dropping oldest turns to leave room for generation."""
    reserve = min(max_new_tokens, max(32, max_seq_len // 2))
    max_prompt_tokens = max(16, max_seq_len - reserve)

    while True:
        # Encode up to `Assistant:` (omitting trailing space so `'Ġ'` merges with first reply word)
        prompt_text = format_chat_prompt(history, user_input, eot_token).rstrip(" ")
        prompt_ids = tokenizer.encode(prompt_text).ids
        if len(prompt_ids) <= max_prompt_tokens or not history:
            break
        history.pop(0)

    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = prompt_ids[-max_prompt_tokens:]
    return prompt_ids


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: list[int],
    penalty: float,
    eot_id: int | None,
) -> torch.Tensor:
    """Apply CTRL-style repetition penalty to previously seen token IDs (excluding EOT)."""
    if penalty == 1.0 or not token_ids:
        return logits
    penalized = logits.clone()
    seen = set(token_ids)
    if eot_id is not None:
        seen.discard(eot_id)
    for tid in seen:
        val = penalized[0, tid]
        penalized[0, tid] = val * penalty if val < 0 else val / penalty
    return penalized


def safe_prefix_len_before_stop(text: str, stop_marker: str) -> int:
    """Return index up to which `text` cannot overlap the start of `stop_marker`."""
    max_overlap = min(len(text), len(stop_marker) - 1)
    for overlap in range(max_overlap, 0, -1):
        if text.endswith(stop_marker[:overlap]):
            return len(text) - overlap
    return len(text)


@torch.no_grad()
def generate_reply_stream(
    model,
    tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    eot_token: str,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> str:
    """Stream assistant tokens live until `<|endoftext|>`, `\\nUser:`, or token budget."""
    model.eval()
    eot_id = tokenizer.token_to_id(eot_token)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated_ids: list[int] = []
    printed_len = 0
    first_emit = True

    sys.stdout.write("Assistant:")
    sys.stdout.flush()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.max_seq_len :]
        logits, _ = model(idx_cond)
        next_logits = apply_repetition_penalty(
            logits[:, -1, :],
            token_ids=idx_cond[0].tolist(),
            penalty=repetition_penalty,
            eot_id=eot_id,
        )
        next_token_id = sample_next_token(
            logits=next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        if eot_id is not None and next_token_id == eot_id:
            break

        generated_ids.append(next_token_id)
        next_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
        idx = torch.cat([idx, next_tensor], dim=1)

        decoded = tokenizer.decode(generated_ids).rstrip("\ufffd")
        stop_idx = decoded.find(STOP_MARKER)
        if stop_idx != -1:
            safe_text = decoded[:stop_idx]
            if len(safe_text) > printed_len:
                delta = safe_text[printed_len:]
                if first_emit and not delta.startswith(" "):
                    delta = " " + delta
                sys.stdout.write(delta)
                sys.stdout.flush()
                printed_len = len(safe_text)
            break

        safe_end = safe_prefix_len_before_stop(decoded, STOP_MARKER)
        if safe_end > printed_len:
            delta = decoded[printed_len:safe_end]
            if first_emit and not delta.startswith(" "):
                delta = " " + delta
            first_emit = False
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed_len = safe_end

    final_decoded = tokenizer.decode(generated_ids)
    stop_idx = final_decoded.find(STOP_MARKER)
    if stop_idx != -1:
        final_decoded = final_decoded[:stop_idx]

    if len(final_decoded) > printed_len:
        delta = final_decoded[printed_len:]
        if first_emit and delta and not delta.startswith(" "):
            delta = " " + delta
        sys.stdout.write(delta)
    sys.stdout.write("\n")
    sys.stdout.flush()

    return final_decoded.strip()


def print_persona_info(
    ckpt_path: Path,
    checkpoint: dict,
    model,
    device: torch.device,
    args: argparse.Namespace,
    history: list[tuple[str, str]],
) -> None:
    step = checkpoint.get("step", "?")
    val_loss = checkpoint.get("best_val_loss")
    loss_str = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "N/A"
    print(
        f"[Persona & Settings]\n"
        f"  Checkpoint        : {ckpt_path} (step={step}, best_val_loss={loss_str})\n"
        f"  Device / Params   : {device} / {model.count_parameters():,} trainable\n"
        f"  Context Window    : {model.config.max_seq_len} tokens (history turns: {len(history)})\n"
        f"  Decoding          : max_new_tokens={args.max_new_tokens}, temp={args.temperature}, "
        f"top_k={args.top_k}, top_p={args.top_p}, rep_penalty={args.repetition_penalty}"
    )


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_chat_checkpoint(args.checkpoint)
    model, tokenizer, cfg, checkpoint, device, resolved_ckpt = load_model_and_tokenizer(
        checkpoint_path=ckpt_path,
        tokenizer_path=args.tokenizer,
    )

    generator: torch.Generator | None = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    history: list[tuple[str, str]] = []
    interactive = sys.stdin.isatty()

    print(
        f"TinyChat Terminal CLI | Loaded {resolved_ckpt} (step={checkpoint.get('step', '?')}, device={device})\n"
        "Commands: /reset (clear history), /persona (show settings), /exit (quit)\n"
        + "-" * 60
    )

    while True:
        try:
            if interactive:
                user_input = input("You: ").strip()
            else:
                raw_line = sys.stdin.readline()
                if raw_line == "":
                    break
                user_input = raw_line.strip()
                if user_input and not user_input.startswith("/"):
                    print(f"You: {user_input}")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/exit", "/quit"):
            print("Goodbye!")
            break
        if cmd == "/reset":
            history.clear()
            print("Conversation history cleared.")
            continue
        if cmd == "/persona":
            print_persona_info(resolved_ckpt, checkpoint, model, device, args, history)
            continue

        prompt_ids = build_prompt_ids_within_budget(
            history=history,
            user_input=user_input,
            tokenizer=tokenizer,
            max_seq_len=model.config.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            eot_token=cfg.data.endoftext_token,
        )
        reply = generate_reply_stream(
            model=model,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            eot_token=cfg.data.endoftext_token,
            device=device,
            generator=generator,
        )
        if reply:
            history.append((user_input, reply))


if __name__ == "__main__":
    main()
