"""Central configuration dataclasses for the Small Language Model (SLM) project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
    """Configuration for dataset downloading, tokenization, and binary sharding."""

    dataset_name: str = "roneneldan/TinyStories"
    dataset_split: str = "train"
    num_samples: int = 20_000
    val_fraction: float = 0.1
    data_dir: Path = Path("data")
    tokenizer_path: Path = Path("data") / "tokenizer.json"
    train_bin_path: Path = Path("data") / "train.bin"
    val_bin_path: Path = Path("data") / "val.bin"
    endoftext_token: str = "<|endoftext|>"
    pad_token: str = "<|pad|>"
    encode_batch_size: int = 1000

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.tokenizer_path = Path(self.tokenizer_path)
        self.train_bin_path = Path(self.train_bin_path)
        self.val_bin_path = Path(self.val_bin_path)
        if not (0.0 < self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {self.num_samples}")


@dataclass
class ModelConfig:
    """Configuration for the Llama-style decoder-only Transformer."""

    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    max_seq_len: int = 256
    multiple_of: int = 64
    ffn_hidden_dim: int | None = None
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    use_torch_rmsnorm: bool = False
    dropout: float = 0.0
    tie_weights: bool = True
    bias: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.multiple_of <= 0:
            raise ValueError(f"multiple_of must be positive, got {self.multiple_of}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def get_ffn_hidden_dim(self) -> int:
        """Compute SwiGLU intermediate dimension rounded up to `multiple_of`."""
        if self.ffn_hidden_dim is not None:
            return self.ffn_hidden_dim
        raw_hidden = int(2 * (4 * self.d_model) / 3)
        return ((raw_hidden + self.multiple_of - 1) // self.multiple_of) * self.multiple_of


@dataclass
class TrainConfig:
    """Configuration for training, evaluation, and checkpointing."""

    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 1000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 25
    eval_interval: int = 50
    eval_iters: int = 4
    checkpoint_dir: Path = Path("checkpoints")
    num_workers: int = 0  # Required on Windows to avoid multiprocessing issues
    num_threads: int = 0  # 0 = use winning all-SMT-thread count (os.cpu_count() = 8)
    preload_ram_max_mb: float = 2048.0  # Preload shards in RAM up to 2 GB (within 5 GB cap)
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        self.checkpoint_dir = Path(self.checkpoint_dir)
        if self.num_workers != 0:
            raise ValueError("num_workers must be 0 for Windows CPU safety")
        if self.batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("batch_size and grad_accum_steps must be positive")


@dataclass
class SLMConfig:
    """Top-level configuration aggregating data, model, and training settings."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to plain Python primitives (safe for checkpoints)."""
        raw = asdict(self)
        return _convert_paths_to_str(raw)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SLMConfig:
        """Reconstruct SLMConfig from a serialized dictionary safely across versions."""
        data_keys = {f.name for f in fields(DataConfig)}
        model_keys = {f.name for f in fields(ModelConfig)}
        train_keys = {f.name for f in fields(TrainConfig)}
        return cls(
            data=DataConfig(**{k: v for k, v in payload.get("data", {}).items() if k in data_keys}),
            model=ModelConfig(**{k: v for k, v in payload.get("model", {}).items() if k in model_keys}),
            train=TrainConfig(**{k: v for k, v in payload.get("train", {}).items() if k in train_keys}),
        )


def _convert_paths_to_str(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert_paths_to_str(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_paths_to_str(v) for v in obj]
    return obj
