from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from minserve.config import ModelConfig
from minserve.engine import MinimalEngine
from minserve.model import QwenForCausalLM
from minserve.sampler import SamplingParams


def _make_hf_qwen2(cfg: ModelConfig) -> Qwen2ForCausalLM:
    hf_cfg = Qwen2Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_word_embeddings,
        eos_token_id=cfg.eos_token_id,
    )
    torch.manual_seed(42)
    return Qwen2ForCausalLM(hf_cfg).eval()


def test_qwen2_prefill_logit_parity() -> None:
    cfg = ModelConfig.tiny(qwen3=False)
    hf_model = _make_hf_qwen2(cfg)

    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())

    input_ids = torch.tensor([[1, 17, 42, 99, 5, 128, 7]], dtype=torch.long)
    with torch.inference_mode():
        hf_logits = hf_model(input_ids=input_ids).logits
        our_logits = ours(input_ids=input_ids)

    max_diff = (hf_logits - our_logits).abs().max().item()
    assert max_diff < 1e-4, f"Prefill logit mismatch: max_diff={max_diff}"


def test_qwen2_greedy_generation_parity() -> None:
    cfg = ModelConfig.tiny(qwen3=False)
    hf_model = _make_hf_qwen2(cfg)

    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())
    engine = MinimalEngine(ours)

    prompt = [1, 12, 34, 56, 78, 90]
    max_new = 16

    with torch.inference_mode():
        hf_out = hf_model.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=cfg.eos_token_id,
        )[0].tolist()
    hf_generated = hf_out[len(prompt) :]

    our_out = engine.generate_ids(
        prompt,
        SamplingParams(max_new_tokens=max_new, temperature=0.0),
    )

    assert our_out.output_ids == hf_generated
    assert our_out.metrics.prompt_tokens == len(prompt)
    assert our_out.metrics.completion_tokens == len(hf_generated)


def test_qwen3_prefill_logit_parity_if_available() -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip("Installed transformers does not include Qwen3ForCausalLM")

    cfg = ModelConfig.tiny(qwen3=True)
    hf_cfg = transformers.Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.resolved_head_dim,
        max_position_embeddings=cfg.max_position_embeddings,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_word_embeddings,
        eos_token_id=cfg.eos_token_id,
    )
    torch.manual_seed(7)
    hf_model = transformers.Qwen3ForCausalLM(hf_cfg).eval()

    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())

    input_ids = torch.tensor([[3, 19, 88, 12, 4]], dtype=torch.long)
    with torch.inference_mode():
        hf_logits = hf_model(input_ids=input_ids).logits
        our_logits = ours(input_ids=input_ids)

    max_diff = (hf_logits - our_logits).abs().max().item()
    assert max_diff < 1e-4, f"Qwen3 prefill logit mismatch: max_diff={max_diff}"


def test_safetensors_single_and_sharded_loading(tmp_path: Path) -> None:
    cfg = ModelConfig.tiny(qwen3=False)
    hf_model = _make_hf_qwen2(cfg)
    cfg_dict = {
        "model_type": "qwen2",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": True,
        "eos_token_id": cfg.eos_token_id,
    }
    # Tied HF checkpoints omit lm_head.weight from safetensors
    sd = {k: v.clone() for k, v in hf_model.state_dict().items() if k != "lm_head.weight"}

    # Single-file checkpoint
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    (single_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(sd, single_dir / "model.safetensors")

    loaded_single = QwenForCausalLM.from_pretrained(single_dir, dtype=torch.float32, device="cpu")
    x = torch.tensor([[4, 9, 15, 22]], dtype=torch.long)
    with torch.inference_mode():
        ref = hf_model(x).logits
        out = loaded_single(x)
    assert (ref - out).abs().max().item() < 1e-4

    # Sharded checkpoint
    shard_dir = tmp_path / "sharded"
    shard_dir.mkdir()
    (shard_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    keys = list(sd.keys())
    mid = len(keys) // 2
    s1 = {k: sd[k] for k in keys[:mid]}
    s2 = {k: sd[k] for k in keys[mid:]}
    save_file(s1, shard_dir / "model-00001-of-00002.safetensors")
    save_file(s2, shard_dir / "model-00002-of-00002.safetensors")
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1} | {
        k: "model-00002-of-00002.safetensors" for k in s2
    }
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    loaded_sharded = QwenForCausalLM.from_pretrained(shard_dir, dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        out_sharded = loaded_sharded(x)
    assert (ref - out_sharded).abs().max().item() < 1e-4
