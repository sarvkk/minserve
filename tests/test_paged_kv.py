from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from minserve.block_manager import BlockManager
from minserve.config import ModelConfig
from minserve.engine import MinimalEngine, PagedEngine
from minserve.kernels.paged_ops import fused_rope_and_kv_write_ref, paged_decode_attention_ref
from minserve.kv_cache import PagedKVCache
from minserve.model import QwenForCausalLM, RotaryEmbedding, apply_rope_1d
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig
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
    torch.manual_seed(2026)
    hf_model = Qwen2ForCausalLM(hf_cfg).eval()
    ours = QwenForCausalLM(cfg).eval()
    ours.load_hf_state_dict(hf_model.state_dict())
    return hf_model, ours


def test_block_manager_radix_prefix_and_lru_eviction() -> None:
    bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)
    bm.assert_invariants()

    # Exact multiple of block_size (8 tokens) must leave >= 1 trailing token uncached
    prompt_a = [10, 11, 12, 13, 20, 21, 22, 23]
    matched, n_toks = bm.match_prefix(prompt_a)
    assert matched == [] and n_toks == 0

    bt_a = bm.allocate_blocks(2)
    bm.register_full_blocks(prompt_a, bt_a, num_computed_tokens=8)
    bm.assert_invariants()
    assert bm.num_cached_blocks == 2
    assert bm.num_active_blocks == 2

    # Second prompt with identical 8 tokens should match only block 0 (4 tokens), leaving >= 1 token
    matched_b, n_toks_b = bm.match_prefix(prompt_a)
    assert len(matched_b) == 1 and n_toks_b == 4
    assert matched_b[0] == bt_a[0]
    bm.assert_invariants()

    # Free A then B -> both blocks remain in radix tree with ref_count == 0
    bm.free_sequence(bt_a)
    bm.free_sequence(matched_b)
    bm.assert_invariants()
    assert bm.num_cached_blocks == 2
    assert bm.num_available_blocks == 6

    # Prompt C (12 tokens) shares all 8 tokens of A + 4 new tokens -> matches 2 blocks!
    prompt_c = prompt_a + [30, 31, 32, 33]
    matched_c, n_toks_c = bm.match_prefix(prompt_c)
    assert len(matched_c) == 2 and n_toks_c == 8
    bt_c = matched_c + bm.allocate_blocks(1)
    bm.register_full_blocks(prompt_c, bt_c, num_computed_tokens=12)
    bm.assert_invariants()

    # Insert an unrelated sequence D (3 blocks) then free both C and D (D freed first -> older LRU)
    prompt_d = [40, 41, 42, 43, 50, 51, 52, 53, 60, 61, 62, 63]
    matched_d, _ = bm.match_prefix(prompt_d)
    assert matched_d == []
    bt_d = bm.allocate_blocks(3)
    bm.register_full_blocks(prompt_d, bt_d, num_computed_tokens=12)
    bm.assert_invariants()
    assert bm.num_available_blocks == 0

    bm.free_sequence(bt_d)  # Freed earlier -> leaves of D evicted before C
    bm.free_sequence(bt_c)
    bm.assert_invariants()
    assert bm.num_available_blocks == 6

    # Allocating 2 new blocks must evict D's tail first, keeping C's prefix intact
    fresh = bm.allocate_blocks(2)
    assert len(fresh) == 2
    assert bm.evictions == 2
    bm.assert_invariants()
    matched_c2, n_toks_c2 = bm.match_prefix(prompt_c)
    assert n_toks_c2 == 8
    bm.free_sequence(matched_c2)
    bm.free_sequence(fresh)
    bm.assert_invariants()


def test_block_manager_concurrent_dedup() -> None:
    bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)
    shared = [1, 2, 3, 4, 5, 6, 7, 8]
    # Both sequences admitted before either finishes prefill
    bt1 = bm.allocate_blocks(2)
    bt2 = bm.allocate_blocks(2)
    bm.register_full_blocks(shared, bt1, num_computed_tokens=8)
    bm.register_full_blocks(shared, bt2, num_computed_tokens=8)
    # bt2 deduplicates to bt1's blocks and returns its private blocks to free pool
    assert bt2 == bt1
    assert bm.num_free_blocks == 4
    bm.assert_invariants()

    bm.free_sequence(bt1)
    bm.free_sequence(bt2)
    assert bm.num_available_blocks == 6
    bm.assert_invariants()


def test_paged_engine_matches_hf_with_chunked_prefill_and_prefix_cache() -> None:
    cfg = ModelConfig.tiny(qwen3=False)
    hf_model, ours = _make_paired_qwen2(cfg)

    shared_sys = list(range(10, 34))  # 24 tokens = 6 blocks at block_size=4
    prompts = [
        shared_sys + [40, 41, 42],
        shared_sys + [50, 51, 52, 53, 54],
        shared_sys[:16] + [60, 61, 62, 63, 64, 65],
        shared_sys + [40, 41, 42, 70, 71],
        [80, 81, 82, 83, 84, 85, 86],
    ]
    max_new_list = [8, 7, 9, 6, 8]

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

    engine = PagedEngine(
        ours,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=3,
            max_num_batched_tokens=10,
            max_model_len=128,
            block_size=4,
            num_blocks=64,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=False,
        ),
    )

    seqs = [engine.add_request(prompts[0], SamplingParams(max_new_tokens=max_new_list[0]))]
    staggered = [
        (2, prompts[1], max_new_list[1]),
        (4, prompts[2], max_new_list[2]),
        (6, prompts[3], max_new_list[3]),
        (8, prompts[4], max_new_list[4]),
    ]
    step_num = 0
    while engine.has_unfinished_requests() or staggered:
        while staggered and staggered[0][0] == step_num:
            _, p, mn = staggered.pop(0)
            seqs.append(engine.add_request(p, SamplingParams(max_new_tokens=mn)))
        stats = engine.step()
        if stats is not None:
            assert stats.total_tokens <= 10
        engine.block_manager.assert_invariants()
        step_num += 1

    assert engine.block_manager.prefix_cache_hits_tokens > 0
    assert engine.block_manager.num_available_blocks == 64

    for i, (seq, ref) in enumerate(zip(seqs, hf_outputs, strict=True)):
        assert seq.status == SequenceStatus.FINISHED
        assert seq.output_ids == ref, f"Seq {i} mismatch: got {seq.output_ids}, expected {ref}"


def test_paged_engine_qwen3_parity() -> None:
    torch.manual_seed(99)
    cfg = ModelConfig.tiny(qwen3=True)
    model = QwenForCausalLM(cfg).eval()

    minimal = MinimalEngine(model)
    paged = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=3,
            max_num_batched_tokens=8,
            max_model_len=64,
            block_size=4,
            num_blocks=48,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=False,
        ),
    )

    prompts = [
        [5, 11, 17, 23, 29, 31, 37, 41, 43],
        [5, 11, 17, 23, 29, 31, 51, 53, 59, 61],
        [9, 18, 27, 36, 45],
    ]
    seqs = [paged.add_request(p, SamplingParams(max_new_tokens=8)) for p in prompts]
    paged.run_to_completion()
    paged.block_manager.assert_invariants()

    for p, seq in zip(prompts, seqs, strict=True):
        ref = minimal.generate_ids(p, SamplingParams(max_new_tokens=8)).output_ids
        assert seq.output_ids == ref


def test_recompute_preemption_preserves_exact_output() -> None:
    torch.manual_seed(17)
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()

    minimal = MinimalEngine(model)
    # Tight pool: 8 blocks x 4 tokens = 32 KV slots.
    # 4 concurrent seqs each start with 6 prompt tokens (8 blocks total), growing to 14 tokens.
    paged = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=32,
            block_size=4,
            num_blocks=8,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            use_triton=False,
        ),
    )

    prompts = [
        [10, 11, 12, 13, 14, 15],
        [20, 21, 22, 23, 24, 25],
        [30, 31, 32, 33, 34, 35],
        [40, 41, 42, 43, 44, 45],
    ]
    seqs = [paged.add_request(p, SamplingParams(max_new_tokens=8)) for p in prompts]
    while paged.has_unfinished_requests():
        paged.step()
        paged.block_manager.assert_invariants()

    assert sum(s.num_preemptions for s in seqs) >= 1
    assert paged.block_manager.num_available_blocks == 8

    for p, seq in zip(prompts, seqs, strict=True):
        assert seq.status == SequenceStatus.FINISHED
        ref = minimal.generate_ids(p, SamplingParams(max_new_tokens=8)).output_ids
        assert seq.output_ids == ref


def test_fused_rope_and_paged_attn_reference_parity() -> None:
    torch.manual_seed(55)
    num_blocks, block_size = 16, 4
    num_q_heads, num_kv_heads, head_dim = 8, 2, 16
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=num_blocks,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )
    rope = RotaryEmbedding(head_dim, rope_theta=10_000.0)

    # Create 2 sequences of context lengths 7 and 10 assigned shuffled non-contiguous blocks
    ctx_lens = [7, 10]
    block_tables = [
        [13, 2, 9],      # seq 0 needs ceil(7/4)=2 blocks -> [13, 2]
        [11, 0, 5, 14],  # seq 1 needs ceil(10/4)=3 blocks -> [11, 0, 5]
    ]

    # Populate prefix tokens (0..ctx_len-2) into paged cache via fused_rope_and_kv_write_ref
    seq_full_k = []
    seq_full_v = []
    for i, ctx_len in enumerate(ctx_lens):
        k_raw = torch.randn((ctx_len, num_kv_heads, head_dim))
        v_raw = torch.randn((ctx_len, num_kv_heads, head_dim))
        q_raw = torch.randn((ctx_len, num_q_heads, head_dim))
        pos = torch.arange(ctx_len, dtype=torch.long)
        cos, sin = rope.forward_1d(pos, dtype=torch.float32)

        # Standard reference RoPE (applied per-token)
        q_std, k_std = apply_rope_1d(q_raw, k_raw, cos, sin)
        seq_full_k.append(k_std)
        seq_full_v.append(v_raw)

        slots = torch.tensor(
            [
                block_tables[i][p // block_size] * block_size + (p % block_size)
                for p in range(ctx_len)
            ],
            dtype=torch.int32,
        )
        q_fused = fused_rope_and_kv_write_ref(
            q_raw, k_raw, v_raw, cos, sin, cache.k_cache[0], cache.v_cache[0], slots
        )
        assert torch.allclose(q_fused, q_std, atol=1e-6)

        # Verify decode attention for the last token against dense SDPA
        q_last = q_fused[-1:].unsqueeze(0)  # (1, 1, H_q, D)
        bt_tensor = torch.tensor([block_tables[i]], dtype=torch.int32)
        ctx_tensor = torch.tensor([ctx_len], dtype=torch.int32)
        scale = 1.0 / math.sqrt(head_dim)
        out_paged = paged_decode_attention_ref(
            q_last.squeeze(0),
            cache.k_cache[0],
            cache.v_cache[0],
            bt_tensor,
            ctx_tensor,
            scale=scale,
        )
        out_dense = F.scaled_dot_product_attention(
            q_std[-1:].transpose(0, 1).unsqueeze(0),
            k_std.transpose(0, 1).unsqueeze(0),
            v_raw.transpose(0, 1).unsqueeze(0),
            is_causal=False,
            scale=scale,
            enable_gqa=True,
        )[0, :, 0, :]
        assert torch.allclose(out_paged[0], out_dense, atol=1e-6)

    # Also verify batched call over both sequences simultaneously
    q_batch = torch.randn((2, num_q_heads, head_dim))
    max_b = max(len(bt) for bt in block_tables)
    bt_pad = torch.tensor([bt + [0] * (max_b - len(bt)) for bt in block_tables], dtype=torch.int32)
    ctx_batch = torch.tensor(ctx_lens, dtype=torch.int32)
    scale = 1.0 / math.sqrt(head_dim)
    batched_out = paged_decode_attention_ref(
        q_batch, cache.k_cache[0], cache.v_cache[0], bt_pad, ctx_batch, scale=scale
    )
    for i in range(len(ctx_lens)):
        dense_i = F.scaled_dot_product_attention(
            q_batch[i : i + 1].unsqueeze(2),
            seq_full_k[i].transpose(0, 1).unsqueeze(0),
            seq_full_v[i].transpose(0, 1).unsqueeze(0),
            is_causal=False,
            scale=scale,
            enable_gqa=True,
        )[0, :, 0, :]
        assert torch.allclose(batched_out[i], dense_i, atol=1e-6)


def test_paged_overflow_guard_raises_cleanly() -> None:
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()
    paged = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=2,
            max_num_batched_tokens=16,
            max_model_len=32,
            block_size=4,
            num_blocks=2,  # 8 tokens max total
            enable_chunked_prefill=True,
            use_triton=False,
        ),
    )
    paged.add_request([10, 11, 12, 13, 14, 15], SamplingParams(max_new_tokens=6))
    with pytest.raises(RuntimeError, match="exceeds total KV pool"):
        paged.run_to_completion()
