from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from minserve.config import ModelConfig
from minserve.engine import ContinuousEngine, MinimalEngine
from minserve.model import QwenForCausalLM
from minserve.sampler import SamplingParams
from minserve.scheduler import SchedulerConfig
from minserve.sequence import SequenceStatus


def _make_paired_qwen2(cfg: ModelConfig) -> tuple[Qwen2ForCausalLM, QwenForCausalLM]:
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
    torch.manual_seed(123)
    hf_model = Qwen2ForCausalLM(hf_cfg).eval()
    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())
    return hf_model, ours


def test_continuous_batching_chunked_prefill_matches_hf_exactly() -> None:
    """Mixed decodes, chunked prefills, queued arrivals, and slot reuse match HF token-for-token."""
    cfg = ModelConfig.tiny(qwen3=False)
    hf_model, ours = _make_paired_qwen2(cfg)

    prompts = [
        [1, 10, 20],
        [4, 8, 15, 16, 23, 42, 7],
        [3, 9, 27, 81, 14, 28, 56, 112, 5, 19, 38, 76, 152, 11, 22],
        [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114, 120, 126, 9],
        [5, 15, 25, 35, 45, 55, 65, 75, 85],
    ]
    max_new_list = [10, 8, 12, 6, 9]

    # Reference outputs from HF generate run independently
    hf_outputs: list[list[int]] = []
    with torch.inference_mode():
        for prompt, max_new in zip(prompts, max_new_list, strict=True):
            out = hf_model.generate(
                torch.tensor([prompt], dtype=torch.long),
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
                eos_token_id=cfg.eos_token_id,
            )[0].tolist()
            hf_outputs.append(out[len(prompt) :])

    # Run all 5 prompts through ContinuousEngine with only 3 slots and 8-token chunk budget
    engine = ContinuousEngine(
        ours,
        scheduler_config=SchedulerConfig(
            max_num_seqs=3,
            max_num_batched_tokens=8,
            max_model_len=128,
            enable_chunked_prefill=True,
        ),
    )

    seqs = [
        engine.add_request(prompts[0], SamplingParams(max_new_tokens=max_new_list[0])),
        engine.add_request(prompts[1], SamplingParams(max_new_tokens=max_new_list[1])),
    ]
    # Stagger remaining requests across decode/prefill steps
    step_num = 0
    staggered = [
        (2, prompts[2], max_new_list[2]),
        (4, prompts[3], max_new_list[3]),
        (7, prompts[4], max_new_list[4]),
    ]
    while engine.has_unfinished_requests() or staggered:
        while staggered and staggered[0][0] == step_num:
            _, p, mn = staggered.pop(0)
            seqs.append(engine.add_request(p, SamplingParams(max_new_tokens=mn)))
        stats = engine.step()
        if stats is not None:
            assert stats.total_tokens <= 8
            # Verify no two running sequences share a KV slot
            active_slots = [s.slot_id for s in engine.scheduler.running]
            assert len(active_slots) == len(set(active_slots))
        step_num += 1

    assert engine.kv_cache.num_free_slots == 3
    assert engine.kv_cache.num_used_slots == 0

    for i, (seq, ref) in enumerate(zip(seqs, hf_outputs, strict=True)):
        assert seq.status == SequenceStatus.FINISHED
        assert seq.output_ids == ref, f"Seq {i} mismatch: got {seq.output_ids}, expected {ref}"


def test_continuous_engine_qwen3_parity_with_minimal_engine() -> None:
    torch.manual_seed(99)
    cfg = ModelConfig.tiny(qwen3=True)
    model = QwenForCausalLM(cfg).eval()

    minimal = MinimalEngine(model)
    continuous = ContinuousEngine(
        model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=2,
            max_num_batched_tokens=6,
            max_model_len=64,
            enable_chunked_prefill=True,
        ),
    )

    prompts = [
        [5, 11, 17, 23, 29, 31, 37, 41, 43],
        [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77],
        [9, 18, 27, 36],
    ]
    seqs = [continuous.add_request(p, SamplingParams(max_new_tokens=8)) for p in prompts]
    continuous.run_to_completion()

    for p, seq in zip(prompts, seqs, strict=True):
        ref = minimal.generate_ids(p, SamplingParams(max_new_tokens=8)).output_ids
        assert seq.output_ids == ref


def test_chunked_prefill_bounds_step_tokens_and_avoids_decode_stall() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()

    long_prompt = list(range(20, 50))  # 30 tokens
    short_prompt = [10, 11, 12]

    # Chunked mode: decode seq keeps advancing every step while 30-tok prompt prefills in chunks
    eng_chunked = ContinuousEngine(
        model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=8,
            max_model_len=128,
            enable_chunked_prefill=True,
        ),
    )
    decode_seq = eng_chunked.add_request(short_prompt, SamplingParams(max_new_tokens=10))
    eng_chunked.step()  # finishes 3-tok prefill, emits first token
    assert len(decode_seq.output_ids) == 1

    long_seq = eng_chunked.add_request(long_prompt, SamplingParams(max_new_tokens=4))
    chunk_steps = 0
    while not long_seq.is_prefill_done:
        prev_len = len(decode_seq.output_ids)
        stats = eng_chunked.step()
        assert stats is not None
        assert stats.total_tokens <= 8
        # Active decode sequence must advance on every chunked prefill step
        assert len(decode_seq.output_ids) == prev_len + 1
        chunk_steps += 1
    assert chunk_steps >= 4  # 30 tokens with 7 tokens/step budget -> 5 steps

    # Non-chunked mode: whole 30-token prompt runs in a single oversized step
    eng_unchunked = ContinuousEngine(
        model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=8,
            max_model_len=128,
            enable_chunked_prefill=False,
        ),
    )
    eng_unchunked.add_request(short_prompt, SamplingParams(max_new_tokens=10))
    eng_unchunked.step()
    long_seq_nc = eng_unchunked.add_request(long_prompt, SamplingParams(max_new_tokens=4))
    stats_nc = eng_unchunked.step()
    assert stats_nc is not None
    assert stats_nc.total_tokens == 31  # 1 decode + 30 full prefill
    assert long_seq_nc.is_prefill_done


def test_slot_recycling_and_max_model_len_boundary() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()

    engine = ContinuousEngine(
        model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=3,
            max_num_batched_tokens=16,
            max_model_len=12,
            enable_chunked_prefill=True,
        ),
    )

    # 12 requests with prompt_len=8 and max_new_tokens=10 -> capped cleanly at max_model_len=12
    seqs = [
        engine.add_request(
            [10 + i, 11, 12, 13, 14, 15, 16, 17],
            SamplingParams(max_new_tokens=10),
        )
        for i in range(12)
    ]
    engine.run_to_completion()

    assert engine.kv_cache.num_free_slots == 3
    assert engine.kv_cache.num_used_slots == 0
    for seq in seqs:
        assert seq.status == SequenceStatus.FINISHED
        assert seq.total_len == 12
        assert len(seq.output_ids) == 4
