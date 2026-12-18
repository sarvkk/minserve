from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from minserve.config import ModelConfig
from minserve.engine import MinimalEngine
from minserve.model import QwenForCausalLM
from minserve.sampler import SamplingParams
from minserve.speculative import (
    NeuralDraftProposer,
    NgramDraftProposer,
    SpeculativeEngine,
    verify_draft_tokens,
)


def _make_paired_qwen2(cfg: ModelConfig, seed: int) -> tuple[Qwen2ForCausalLM, QwenForCausalLM]:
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
    torch.manual_seed(seed)
    hf_model = Qwen2ForCausalLM(hf_cfg).eval()
    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())
    return hf_model, ours


def test_greedy_speculative_neural_and_ngram_match_hf_exactly() -> None:
    target_cfg = ModelConfig.tiny(qwen3=False)
    draft_cfg = ModelConfig(**{**target_cfg.__dict__, "num_hidden_layers": 1})

    hf_target, target_model = _make_paired_qwen2(target_cfg, seed=101)
    _, draft_model = _make_paired_qwen2(draft_cfg, seed=202)

    prompt = [3, 14, 15, 92, 65, 35, 89, 79]
    max_new = 24

    with torch.inference_mode():
        hf_out = hf_target.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=target_cfg.eos_token_id,
        )[0].tolist()
    ref_ids = hf_out[len(prompt) :]

    for k in (1, 3, 5):
        proposer = NeuralDraftProposer(draft_model, max_seq_len=128, block_size=4, use_triton=False)
        engine = SpeculativeEngine(
            target_model=target_model,
            proposer=proposer,
            num_speculative_tokens=k,
            max_seq_len=128,
            block_size=4,
            use_triton=False,
        )
        out = engine.generate_ids(prompt, SamplingParams(max_new_tokens=max_new, temperature=0.0))
        assert out.output_ids == ref_ids, f"Neural spec K={k} mismatch vs HF"

    ngram_engine = SpeculativeEngine(
        target_model=target_model,
        proposer=NgramDraftProposer(ngram_size=3),
        num_speculative_tokens=4,
        max_seq_len=128,
        block_size=4,
        use_triton=False,
    )
    ngram_out = ngram_engine.generate_ids(
        prompt, SamplingParams(max_new_tokens=max_new, temperature=0.0)
    )
    assert ngram_out.output_ids == ref_ids


def test_self_drafting_achieves_100pct_acceptance_and_exact_parity() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(**{**ModelConfig.tiny(qwen3=False).__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()

    minimal = MinimalEngine(model)
    proposer = NeuralDraftProposer(
        model, max_seq_len=128, block_size=4, use_triton=False, use_cudagraph=False
    )
    spec = SpeculativeEngine(
        target_model=model,
        proposer=proposer,
        num_speculative_tokens=4,
        max_seq_len=128,
        block_size=4,
        use_triton=False,
        use_cudagraph=False,
    )

    prompt = [7, 13, 19, 23, 29, 31]
    params = SamplingParams(max_new_tokens=25, temperature=0.0)
    ref = minimal.generate_ids(prompt, params).output_ids
    out = spec.generate_ids(prompt, params)

    assert out.output_ids == ref
    assert out.metrics.acceptance_rate == 1.0
    assert out.metrics.mean_tokens_per_round > 4.0


def test_stochastic_rejection_sampling_preserves_exact_distribution() -> None:
    params = SamplingParams(max_new_tokens=4, temperature=1.0)
    target_logits = torch.tensor(
        [
            [2.0, 0.5, -1.0, 1.2, 0.0, -0.4],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        ],
        dtype=torch.float32,
    )
    p_true = torch.softmax(target_logits[0], dim=-1)
    q_logits = torch.tensor([0.2, 1.8, 0.9, -0.8, 1.1, 0.3], dtype=torch.float32)
    q_probs = torch.softmax(q_logits, dim=-1).unsqueeze(0)

    num_trials = 40_000
    gen = torch.Generator().manual_seed(1234)

    # (a) Dense mismatched draft distribution q
    counts_dense = torch.zeros(6, dtype=torch.float64)
    draft_draws = torch.multinomial(
        q_probs[0], num_samples=num_trials, replacement=True, generator=gen
    )
    for idx in draft_draws.tolist():
        emitted, _ = verify_draft_tokens(
            [idx], q_probs, target_logits, params, generator=gen
        )
        counts_dense[emitted[0]] += 1.0
    p_emp_dense = (counts_dense / num_trials).to(torch.float32)
    tvd_dense = 0.5 * float((p_emp_dense - p_true).abs().sum().item())
    max_err_dense = float((p_emp_dense - p_true).abs().max().item())
    assert tvd_dense < 0.01, f"Dense rejection sampling TVD={tvd_dense}"
    assert max_err_dense < 0.01, f"Dense rejection sampling max_err={max_err_dense}"

    # (b) One-hot n-gram draft distribution (draft_probs=None)
    counts_onehot = torch.zeros(6, dtype=torch.float64)
    for _ in range(num_trials):
        emitted, _ = verify_draft_tokens(
            [2], None, target_logits, params, generator=gen
        )
        counts_onehot[emitted[0]] += 1.0
    p_emp_onehot = (counts_onehot / num_trials).to(torch.float32)
    tvd_onehot = 0.5 * float((p_emp_onehot - p_true).abs().sum().item())
    max_err_onehot = float((p_emp_onehot - p_true).abs().max().item())
    assert tvd_onehot < 0.01, f"One-hot rejection sampling TVD={tvd_onehot}"
    assert max_err_onehot < 0.01, f"One-hot rejection sampling max_err={max_err_onehot}"


def test_ngram_proposer_hits_on_repetitive_rag_pattern() -> None:
    proposer = NgramDraftProposer(ngram_size=3)
    # Prompt contains pattern [10, 20, 30] -> [40, 50, 60, 70] and ends with [10, 20, 30]
    tokens = [5, 6, 10, 20, 30, 40, 50, 60, 70, 8, 9, 10, 20, 30]
    draft, probs = proposer.propose(tokens, num_draft=4, params=SamplingParams())
    assert probs is None
    assert draft == [40, 50, 60, 70]

    torch.manual_seed(9)
    cfg = ModelConfig(**{**ModelConfig.tiny(qwen3=False).__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()
    minimal = MinimalEngine(model)
    spec = SpeculativeEngine(
        target_model=model,
        proposer=proposer,
        num_speculative_tokens=4,
        max_seq_len=128,
        block_size=4,
        use_triton=False,
    )
    params = SamplingParams(max_new_tokens=16, temperature=0.0)
    assert (
        spec.generate_ids(tokens, params).output_ids
        == minimal.generate_ids(tokens, params).output_ids
    )


def test_speculative_qwen3_parity() -> None:
    torch.manual_seed(77)
    target_cfg = ModelConfig(**{**ModelConfig.tiny(qwen3=True).__dict__, "eos_token_id": None})
    draft_cfg = ModelConfig(**{**target_cfg.__dict__, "num_hidden_layers": 1})
    target_model = QwenForCausalLM(target_cfg).eval()
    torch.manual_seed(88)
    draft_model = QwenForCausalLM(draft_cfg).eval()

    minimal = MinimalEngine(target_model)
    spec = SpeculativeEngine(
        target_model=target_model,
        proposer=NeuralDraftProposer(draft_model, max_seq_len=128, block_size=4, use_triton=False),
        num_speculative_tokens=4,
        max_seq_len=128,
        block_size=4,
        use_triton=False,
    )
    prompt = [4, 8, 15, 16, 23, 42, 7]
    params = SamplingParams(max_new_tokens=20, temperature=0.0)
    assert (
        spec.generate_ids(prompt, params).output_ids
        == minimal.generate_ids(prompt, params).output_ids
    )
