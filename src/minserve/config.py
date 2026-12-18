from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Architecture configuration compatible with Qwen2, Qwen2.5, and Qwen3."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = True
    qk_norm: bool = False
    eos_token_id: int | None = 151645
    model_type: str = "qwen2"

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads}) when head_dim is unset."
                )
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )

    @property
    def resolved_head_dim(self) -> int:
        assert self.head_dim is not None
        return self.head_dim

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        model_type = data.get("model_type", "qwen2")
        is_qwen3 = model_type == "qwen3"
        eos = data.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0] if eos else None
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data.get("num_key_value_heads", data["num_attention_heads"])),
            head_dim=int(data["head_dim"]) if data.get("head_dim") is not None else None,
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            attention_bias=bool(data.get("attention_bias", not is_qwen3)),
            qk_norm=bool(data.get("qk_norm", is_qwen3)),
            eos_token_id=eos,
            model_type=model_type,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_pretrained(cls, model_id_or_dir: str | Path) -> ModelConfig:
        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            return cls.from_json(local_path / "config.json")
        if local_path.is_file():
            return cls.from_json(local_path)

        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=str(model_id_or_dir), filename="config.json")
        return cls.from_json(cfg_path)

    @classmethod
    def tiny(cls, *, qwen3: bool = False) -> ModelConfig:
        """Tiny 2-layer config for fast CPU unit and HF-parity tests."""
        return cls(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            rope_theta=10_000.0,
            tie_word_embeddings=True,
            attention_bias=not qwen3,
            qk_norm=qwen3,
            eos_token_id=2,
            model_type="qwen3" if qwen3 else "qwen2",
        )


PRESET_CONFIGS: dict[str, ModelConfig] = {
    "qwen2.5-0.5b": ModelConfig(
        vocab_size=151_936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32_768,
        tie_word_embeddings=True,
        attention_bias=True,
        qk_norm=False,
        model_type="qwen2",
    ),
    "qwen2.5-1.5b": ModelConfig(
        vocab_size=151_936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=32_768,
        tie_word_embeddings=True,
        attention_bias=True,
        qk_norm=False,
        model_type="qwen2",
    ),
    "qwen2.5-3b": ModelConfig(
        vocab_size=151_936,
        hidden_size=2048,
        intermediate_size=11_008,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=32_768,
        tie_word_embeddings=True,
        attention_bias=True,
        qk_norm=False,
        model_type="qwen2",
    ),
    "qwen2.5-7b": ModelConfig(
        vocab_size=152_064,
        hidden_size=3584,
        intermediate_size=18_944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=131_072,
        tie_word_embeddings=False,
        attention_bias=True,
        qk_norm=False,
        model_type="qwen2",
    ),
    "qwen3-4b": ModelConfig(
        vocab_size=151_936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=40_960,
        tie_word_embeddings=True,
        attention_bias=False,
        qk_norm=True,
        model_type="qwen3",
    ),
}
