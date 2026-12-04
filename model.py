"""Llama-style decoder-only Small Language Model (SLM) architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def make_norm(config: ModelConfig) -> nn.Module:
    """Construct configured RMSNorm implementation."""
    if config.use_torch_rmsnorm and hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
    return RMSNorm(config.d_model, eps=config.rms_norm_eps)


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables with shape (1, 1, max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    half_dim = head_dim // 2
    return (
        freqs.cos().view(1, 1, max_seq_len, half_dim),
        freqs.sin().view(1, 1, max_seq_len, half_dim),
    )


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotation to query and key tensors of shape (B, n_heads, T, head_dim)."""
    seq_len = q.shape[2]
    c = cos[:, :, :seq_len, :]
    s = sin[:, :, :seq_len, :]
    if c.dtype != q.dtype:
        c = c.to(dtype=q.dtype)
        s = s.to(dtype=q.dtype)

    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
    k_rot = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with fused QKV projection, RoPE, and SDPA."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, cos, sin)

        attn_dropout = self.dropout if (self.training and self.dropout > 0.0) else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=attn_dropout, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        out = self.o_proj(out)
        if self.training and self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=True)
        return out


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network with fused gate/up projection."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.get_ffn_hidden_dim()
        self.dropout = config.dropout
        self.gate_up_proj = nn.Linear(config.d_model, 2 * hidden_dim, bias=config.bias)
        self.down_proj = nn.Linear(hidden_dim, config.d_model, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        out = self.down_proj(F.silu(gate) * up)
        if self.training and self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=True)
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style Transformer block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = make_norm(config)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SmallLanguageModel(nn.Module):
    """Decoder-only Llama-style Small Language Model (~4.26M trainable parameters)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = make_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Apply GPT/Llama depth scaling to residual output projections
        resid_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        x = self.tok_emb(input_ids)
        if self.training and self.config.dropout > 0.0:
            x = F.dropout(x, p=self.config.dropout, training=True)
        for block in self.layers:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return exact parameter count (deduplicating weight-tied parameters)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def print_parameter_summary(self) -> int:
        """Print exact trainable parameter count and architecture summary."""
        trainable = self.count_parameters(trainable_only=True)
        total = self.count_parameters(trainable_only=False)
        emb_params = self.tok_emb.weight.numel()
        block_params = sum(p.numel() for p in self.layers.parameters())
        norm_params = self.norm.weight.numel()
        print(
            f"SmallLanguageModel | layers={self.config.n_layers}, d_model={self.config.d_model}, "
            f"heads={self.config.n_heads}, ffn_hidden={self.config.get_ffn_hidden_dim()}, "
            f"vocab={self.config.vocab_size}, seq_len={self.config.max_seq_len}, "
            f"tied_weights={self.config.tie_weights}"
        )
        print(
            f"Trainable parameters: {trainable:,} ({trainable / 1e6:.3f}M) | "
            f"Total: {total:,} | Breakdown -> emb: {emb_params:,}, blocks: {block_params:,}, "
            f"final_norm: {norm_params:,}"
        )
        return trainable
