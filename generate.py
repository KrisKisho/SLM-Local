"""Autoregressive streaming text generation CLI for the trained SLM."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
from typing import Iterator

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from config import SLMConfig
from model import SmallLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained SLM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best.pt"),
        help="Path to checkpoint file (default: checkpoints/best.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizer.json"),
        help="Path to Hugging Face tokenizer JSON (default: data/tokenizer.json).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help='Prompt text to condition generation (default: "Once upon a time").',
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum number of tokens to generate (default: 128).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature; 0 uses greedy decoding (default: 0.8).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=40,
        help="Top-k filtering threshold; <= 0 disables (default: 40).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus (top-p) probability threshold; >= 1.0 or <= 0 disables (default: 0.9).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling.",
    )
    return parser.parse_args()


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID from logits of shape (1, vocab_size)."""
    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    scaled_logits = logits / temperature

    if top_k > 0:
        k = min(top_k, scaled_logits.size(-1))
        top_vals, _ = torch.topk(scaled_logits, k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above top_p, keeping the first token above threshold
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        remove_mask = sorted_mask.scatter(1, sorted_indices, sorted_mask)
        scaled_logits = scaled_logits.masked_fill(remove_mask, float("-inf"))

    probs = F.softmax(scaled_logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())


def encode_prompt_ids(
    tokenizer: Tokenizer, prompt: str, eot_token: str
) -> tuple[list[int], int | None]:
    """Encode prompt text into token IDs, falling back to EOT when empty."""
    eot_id = tokenizer.token_to_id(eot_token)
    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        if eot_id is None:
            raise ValueError("Prompt encoded to empty sequence and no <|endoftext|> token found.")
        prompt_ids = [eot_id]
    return prompt_ids, eot_id


@torch.no_grad()
def iter_generate_tokens(
    model: SmallLanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eot_token: str,
    device: torch.device,
    seed: int | None = None,
    cancel_event: threading.Event | None = None,
) -> Iterator[tuple[str, int, str | None]]:
    """Yield `(delta_text, generated_count, stop_reason)` incrementally during decoding."""
    model.eval()
    prompt_ids, eot_id = encode_prompt_ids(tokenizer, prompt, eot_token)

    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []
    printed_text = ""
    stop_reason = "length"

    for _ in range(max_new_tokens):
        if cancel_event is not None and cancel_event.is_set():
            stop_reason = "cancelled"
            break

        idx_cond = idx[:, -model.config.max_seq_len :]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :]

        next_token_id = sample_next_token(
            logits=next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        if eot_id is not None and next_token_id == eot_id:
            stop_reason = "eot"
            break

        generated_ids.append(next_token_id)
        next_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
        idx = torch.cat([idx, next_tensor], dim=1)

        decoded = tokenizer.decode(generated_ids)
        # Hold back incomplete trailing replacement characters from multi-byte UTF-8 sequences
        valid_decoded = decoded.rstrip("\ufffd")
        if len(valid_decoded) > len(printed_text):
            delta = valid_decoded[len(printed_text) :]
            printed_text = valid_decoded
            yield delta, len(generated_ids), None

    final_decoded = tokenizer.decode(generated_ids)
    final_delta = final_decoded[len(printed_text) :] if len(final_decoded) > len(printed_text) else ""
    yield final_delta, len(generated_ids), stop_reason


def stream_generate(
    model: SmallLanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eot_token: str,
    device: torch.device,
) -> str:
    """Generate tokens autoregressively and stream decoded UTF-8 text to stdout."""
    sys.stdout.write(prompt)
    sys.stdout.flush()

    chunks: list[str] = []
    for delta, _, _ in iter_generate_tokens(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eot_token=eot_token,
        device=device,
    ):
        if delta:
            chunks.append(delta)
            sys.stdout.write(delta)
            sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()
    return prompt + "".join(chunks)


def load_model_and_tokenizer(
    checkpoint_path: Path,
    tokenizer_path: Path,
    device: torch.device | None = None,
) -> tuple[SmallLanguageModel, Tokenizer, SLMConfig, dict, torch.device, Path]:
    """Load model checkpoint, config, and tokenizer onto the target device."""
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Run `python prepare_data.py` first."
        )
    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(resolved_ckpt, map_location=target_device, weights_only=True)
    cfg = SLMConfig.from_dict(checkpoint["config"]) if "config" in checkpoint else SLMConfig()

    model = SmallLanguageModel(cfg.model).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return model, tokenizer, cfg, checkpoint, target_device, resolved_ckpt


def resolve_checkpoint_path(requested_path: Path) -> Path:
    if requested_path.exists():
        return requested_path
    fallback = Path("checkpoints/latest.pt")
    if requested_path == Path("checkpoints/best.pt") and fallback.exists():
        print(f"Note: {requested_path} not found, falling back to {fallback}")
        return fallback
    raise FileNotFoundError(f"Checkpoint not found: {requested_path}")


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, tokenizer, cfg, checkpoint, device, resolved_ckpt = load_model_and_tokenizer(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
    )

    step = checkpoint.get("step", "?")
    print(f"Loaded {resolved_ckpt} (step={step}, device={device})\n" + "-" * 50)
    stream_generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eot_token=cfg.data.endoftext_token,
        device=device,
    )


if __name__ == "__main__":
    main()
