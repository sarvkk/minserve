from __future__ import annotations

import asyncio
import math

import httpx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minserve.config import PRESET_CONFIGS, ModelConfig
from minserve.cudagraph import CUDAGraphRunner
from minserve.engine import ContinuousEngine, MinimalEngine, PagedEngine
from minserve.kernels import (
    W4A16Linear,
    dequantize_w4a16,
    dequantize_w4a16_ref,
    fused_rope_and_kv_write_ref,
    pack_w4a16_weight,
    paged_decode_attention_ref,
    paged_prefill_attention_ref,
    quantize_kv_tensor,
    resolve_group_size,
    w4a16_linear,
)
from minserve.kernels.paged_ops import TRITON_AVAILABLE
from minserve.kernels.w4a16_ops import _select_split_k
from minserve.kv_cache import PagedKVCache, resolve_kv_cache_dtype
from minserve.model import QwenForCausalLM
from minserve.roofline import w4a16_weight_bytes, weight_bytes
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig, SchedulerConfig
from minserve.server import create_app
from minserve.speculative import NeuralDraftProposer, NgramDraftProposer, SpeculativeEngine


def _tiny_config(qk_norm: bool = False) -> ModelConfig:
    return ModelConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=256,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_bias=True,
        head_dim=16,
        qk_norm=qk_norm,
    )


@pytest.mark.parametrize(
    "m,n,k,group_size,num_sms,expected",
    [
        (1, 22016, 2048, 128, 108, 1),  # gate_up_proj already has 344 CTAs
        (16, 6912, 2048, 128, 108, 1),  # exactly one wave
        (1, 2048, 11008, 128, 108, 3),  # down_proj: 96 CTAs, 28/29/29 groups
        (1, 2048, 11008, 128, 64, 2),
        (1, 2048, 11008, 128, 132, 4),
        (1, 2048, 448, 64, 108, 1),  # too few K tiles
        (1, 2048, 1024, 512, 108, 2),  # only two groups
        (127, 4160, 2048, 128, 512, 1),  # two partials exceed 4 MiB
    ],
)
def test_w4a16_split_k(m, n, k, group_size, num_sms, expected) -> None:
    block_m = 16 if m <= 16 else 64
    assert _select_split_k(m, n, k, block_m, 64, 64, group_size, num_sms) == expected


@pytest.mark.skipif(
    not (TRITON_AVAILABLE and torch.cuda.is_available()), reason="requires Triton CUDA"
)
@pytest.mark.parametrize("group_size,k", [(8, 152), (64, 576), (128, 11008), (256, 1792)])
def test_w4a16_group_boundaries_cuda(group_size: int, k: int) -> None:
    # Power-of-two inputs and scales keep the FP32 sums exact. The
    # partial N tile and uneven group counts exercise both masks and splits.
    x = torch.full((1, k), 0.125, device="cuda", dtype=torch.float16)
    scales = (2 ** (torch.arange(k // group_size, device="cuda") % 3)).half()
    weight = (7 * scales.repeat_interleave(group_size)).expand(67, -1)
    qweight, packed_scales = pack_w4a16_weight(weight, group_size)
    actual = w4a16_linear(x, qweight, packed_scales, group_size=group_size)
    expected = (weight.float().sum(dim=1) * 0.125).half().unsqueeze(0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_resolve_group_size() -> None:
    assert resolve_group_size(2048, 128) == 128
    assert resolve_group_size(96, 128) == 32
    assert resolve_group_size(64, 128) == 64
    assert resolve_group_size(40, 128) == 8
    with pytest.raises(ValueError):
        resolve_group_size(12, 8)
    with pytest.raises(ValueError):
        resolve_group_size(64, 24)
    with pytest.raises(ValueError):
        resolve_group_size(64, 4)


def test_w4a16_pack_dequant_extremes_and_layout() -> None:
    # Exact symmetric grid multiples of amax/7 round-trip losslessly.
    vals = torch.tensor(
        [[-7.0, -6.0, -3.0, -1.0, 0.0, 1.0, 4.0, 7.0] * 2],
        dtype=torch.float32,
    ).repeat(32, 1)
    qweight, scales = pack_w4a16_weight(vals, group_size=16)
    assert qweight.dtype == torch.int32
    assert qweight.shape == (2, 32)
    assert qweight.is_contiguous()
    assert scales.shape == (1, 32)
    assert scales.is_contiguous()

    deq = dequantize_w4a16_ref(qweight, scales, group_size=16, out_dtype=torch.float32).t()
    assert torch.allclose(deq, vals, atol=1e-5, rtol=1e-5)

    # Also test bit-31 sign nibble (+7 -> nibble 15 in slot 7) without signed int32 overflow.
    hi_vals = torch.full((16, 16), 7.0, dtype=torch.float32)
    hi_vals[:, 0] = -7.0
    qw_hi, sc_hi = pack_w4a16_weight(hi_vals, group_size=16)
    deq_hi = dequantize_w4a16_ref(qw_hi, sc_hi, group_size=16, out_dtype=torch.float32).t()
    assert torch.allclose(deq_hi, hi_vals, atol=1e-5, rtol=1e-5)
    assert int(((qw_hi[1, 0] >> 28) & 0xF).item()) == 15

    # All-zero weight column in float16 must not underflow scale to zero / NaN.
    zero_w = torch.zeros((16, 64), dtype=torch.float16)
    qw_z, sc_z = pack_w4a16_weight(zero_w, group_size=32)
    deq_z = dequantize_w4a16_ref(qw_z, sc_z, group_size=32, out_dtype=torch.float16)
    assert torch.isfinite(deq_z).all()
    assert torch.equal(deq_z, torch.zeros((64, 16), dtype=torch.float16))


@pytest.mark.parametrize("m_shape", [(0,), (1,), (4,), (32,), (2, 3)])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("in_features", [96, 128])
def test_w4a16_linear_shapes_and_memory(
    m_shape: tuple[int, ...],
    use_bias: bool,
    in_features: int,
) -> None:
    torch.manual_seed(42)
    out_features = 48
    lin = nn.Linear(in_features, out_features, bias=use_bias)
    qlin = W4A16Linear.from_linear(lin, group_size=128)
    assert qlin.weight_bytes() < sum(p.numel() * p.element_size() for p in lin.parameters())

    x = torch.randn((*m_shape, in_features), dtype=torch.float32)
    y_ref = w4a16_linear(
        x, qlin.qweight, qlin.scales, qlin.bias, group_size=qlin.group_size, use_triton=False
    )
    y_mod = qlin(x, use_triton=False)
    assert y_mod.shape == (*m_shape, out_features)
    assert torch.equal(y_mod, y_ref)

    if x.numel() > 0:
        y_fp = lin(x)
        cos = F.cosine_similarity(y_mod.reshape(-1), y_fp.reshape(-1), dim=0).item()
        assert cos > 0.99


@pytest.mark.parametrize("qk_norm", [False, True])
def test_model_quantize_w4a16_and_cpu_graph_runner(qk_norm: bool) -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(qk_norm=qk_norm)
    model = QwenForCausalLM(cfg).eval()
    fp_bytes = model.weight_memory_bytes()
    prompt = torch.tensor([[1, 5, 9, 13, 21]], dtype=torch.long)
    with torch.inference_mode():
        logits_fp = model(prompt)[:, -1, :]

    model.quantize_w4a16(group_size=128)
    # Idempotent second call
    model.quantize_w4a16(group_size=128)
    q_bytes = model.weight_memory_bytes()
    assert q_bytes < fp_bytes
    assert isinstance(model.model.embed_tokens.weight, nn.Parameter)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for layer in model.model.layers:
        assert isinstance(layer.self_attn.qkv_proj, W4A16Linear)
        assert isinstance(layer.self_attn.o_proj, W4A16Linear)
        assert isinstance(layer.mlp.gate_up_proj, W4A16Linear)
        assert isinstance(layer.mlp.down_proj, W4A16Linear)

    with torch.inference_mode():
        logits_q = model(prompt)[:, -1, :]
    cos = F.cosine_similarity(logits_q.reshape(-1), logits_fp.reshape(-1), dim=0).item()
    assert cos > 0.99

    # Verify CUDAGraphRunner CPU fallback works transparently on quantized weights
    kv = PagedKVCache.from_config(
        cfg, num_blocks=16, block_size=8, dtype=torch.float32, device="cpu"
    )
    runner = CUDAGraphRunner(model=model, kv_cache=kv, max_model_len=64, batch_sizes=(1, 2, 4))
    out = runner.replay(
        input_ids=torch.tensor([1, 2], dtype=torch.long),
        position_ids=torch.tensor([0, 0], dtype=torch.long),
        slot_mapping=torch.tensor([0, 8], dtype=torch.int32),
        block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
        context_lens=torch.tensor([1, 1], dtype=torch.int32),
    )
    assert out.shape == (2, cfg.vocab_size)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "int8"])
def test_paged_kv_cache_quantized_ops_and_sentinels(kv_cache_dtype: str) -> None:
    torch.manual_seed(11)
    num_layers, num_blocks, h_q, h_kv, block_size, head_dim = 2, 16, 4, 2, 8, 128
    kv_q = PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device="cpu",
        kv_cache_dtype=kv_cache_dtype,
    )
    kv_bf = PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device="cpu",
        kv_cache_dtype="auto",
    )
    assert kv_q.dtype == resolve_kv_cache_dtype(kv_cache_dtype, torch.bfloat16)
    ratio = kv_q.memory_bytes() / kv_bf.memory_bytes()
    assert 0.50 < ratio < 0.53  # 1 byte + 4-byte fp32 scale per 128-dim vector = 0.5156x

    # Verify write_tokens + gather_sequence_kv round-trip & slot=-1 sentinel
    kv_q.k_cache[0].fill_(0)
    kv_q.v_cache[0].fill_(0)
    assert kv_q.k_scales is not None and kv_q.v_scales is not None
    kv_q.k_scales[0].fill_(7.0)
    kv_q.v_scales[0].fill_(9.0)

    k_in = torch.randn((5, h_kv, head_dim), dtype=torch.bfloat16)
    v_in = torch.randn((5, h_kv, head_dim), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1, -1, 2, 8], dtype=torch.int32)
    kv_q.write_tokens(0, k_in, v_in, slots)
    assert float(kv_q.k_scales[0][0, 0, 3].item()) == 7.0  # untouched slot

    k_g, v_g = kv_q.gather_sequence_kv(0, [0, 1], kv_len=2)
    assert k_g.shape == (h_kv, 2, head_dim)
    assert (
        F.cosine_similarity(
            k_g.float().reshape(-1), k_in[:2].transpose(0, 1).float().reshape(-1), dim=0
        )
        > 0.99
    )
    assert (
        F.cosine_similarity(
            v_g.float().reshape(-1), v_in[:2].transpose(0, 1).float().reshape(-1), dim=0
        )
        > 0.99
    )

    # Verify fused_rope_and_kv_write_ref sentinel preserves both cache and scales
    kv_q.k_scales[0][0, :, 3] = 5.0
    kv_q.v_scales[0][0, :, 3] = 6.0
    q = torch.randn((4, h_q, head_dim), dtype=torch.float32)
    k = torch.randn((4, h_kv, head_dim), dtype=torch.float32)
    v = torch.randn((4, h_kv, head_dim), dtype=torch.float32)
    cos = torch.ones((4, head_dim), dtype=torch.float32)
    sin = torch.zeros((4, head_dim), dtype=torch.float32)
    rope_slots = torch.tensor([16, -1, 17, 18], dtype=torch.int32)
    k_before = kv_q.k_cache[0][0, :, 3, :].clone()
    fused_rope_and_kv_write_ref(
        q,
        k,
        v,
        cos,
        sin,
        kv_q.k_cache[0],
        kv_q.v_cache[0],
        rope_slots,
        kv_q.k_scales[0],
        kv_q.v_scales[0],
    )
    assert torch.equal(kv_q.k_cache[0][0, :, 3, :], k_before)
    assert torch.all(kv_q.k_scales[0][0, :, 3] == 5.0)
    assert torch.all(kv_q.v_scales[0][0, :, 3] == 6.0)

    # Compare decode + prefill attention against unquantized float32 cache
    kv_fp = PagedKVCache(
        num_layers=1,
        num_blocks=num_blocks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )
    kv_q_test = PagedKVCache(
        num_layers=1,
        num_blocks=num_blocks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
        kv_cache_dtype=kv_cache_dtype,
    )
    assert kv_q_test.k_scales is not None and kv_q_test.v_scales is not None
    total_toks = 40
    k_all = torch.randn((total_toks, h_kv, head_dim), dtype=torch.float32)
    v_all = torch.randn((total_toks, h_kv, head_dim), dtype=torch.float32)
    slot_all = torch.arange(total_toks, dtype=torch.int32)
    kv_fp.write_tokens(0, k_all, v_all, slot_all)
    kv_q_test.write_tokens(0, k_all, v_all, slot_all)

    scale = 1.0 / math.sqrt(head_dim)
    q_dec = torch.randn((3, h_q, head_dim), dtype=torch.float32)
    bt = torch.tensor([[0, 1, 2], [2, 3, 4], [99, 99, 99]], dtype=torch.int32)
    ctxs = torch.tensor([20, 24, 0], dtype=torch.int32)
    out_fp = paged_decode_attention_ref(q_dec, kv_fp.k_cache[0], kv_fp.v_cache[0], bt, ctxs, scale)
    out_q = paged_decode_attention_ref(
        q_dec,
        kv_q_test.k_cache[0],
        kv_q_test.v_cache[0],
        bt,
        ctxs,
        scale,
        k_scales=kv_q_test.k_scales[0],
        v_scales=kv_q_test.v_scales[0],
    )
    assert torch.all(out_q[2] == 0.0)
    assert F.cosine_similarity(out_q[:2].reshape(-1), out_fp[:2].reshape(-1), dim=0) > 0.995

    q_pre = torch.randn((15, h_q, head_dim), dtype=torch.float32)
    q_starts = torch.tensor([0, 7, 15], dtype=torch.int32)
    kv_lens = torch.tensor([7, 20], dtype=torch.int32)
    start_pos = torch.tensor([0, 12], dtype=torch.int32)
    bt_pre = torch.tensor([[0, 0, 0], [0, 1, 2]], dtype=torch.int32)
    pre_fp = paged_prefill_attention_ref(
        q_pre, kv_fp.k_cache[0], kv_fp.v_cache[0], q_starts, kv_lens, start_pos, bt_pre, 8, scale
    )
    pre_q = paged_prefill_attention_ref(
        q_pre,
        kv_q_test.k_cache[0],
        kv_q_test.v_cache[0],
        q_starts,
        kv_lens,
        start_pos,
        bt_pre,
        8,
        scale,
        k_scales=kv_q_test.k_scales[0],
        v_scales=kv_q_test.v_scales[0],
    )
    assert F.cosine_similarity(pre_q.reshape(-1), pre_fp.reshape(-1), dim=0) > 0.995


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8", "int8"])
def test_paged_engine_w4a16_and_quantized_kv_e2e(kv_cache_dtype: str) -> None:
    torch.manual_seed(99)
    cfg = _tiny_config(qk_norm=False)
    model = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)
    sched_cfg = PagedSchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=12,
        max_model_len=64,
        block_size=4,
        num_blocks=20,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        use_triton=False,
        kv_cache_dtype=kv_cache_dtype,
    )
    engine = PagedEngine(model=model, scheduler_config=sched_cfg)
    shared = [3, 4, 5, 6, 7, 8, 9, 10]
    engine.add_request(
        shared + [11, 12], SamplingParams(max_new_tokens=6, temperature=0.0, ignore_eos=True)
    )
    engine.add_request(
        shared + [13, 14], SamplingParams(max_new_tokens=6, temperature=0.0, ignore_eos=True)
    )
    engine.add_request(
        shared + [15, 16, 17, 18],
        SamplingParams(max_new_tokens=8, temperature=0.0, ignore_eos=True),
    )
    engine.add_request(
        shared + [19, 20, 21, 22],
        SamplingParams(max_new_tokens=8, temperature=0.0, ignore_eos=True),
    )
    finished = engine.run_to_completion()
    assert len(finished) == 4
    for seq in finished:
        assert len(seq.output_ids) == seq.sampling_params.max_new_tokens
    assert engine.block_manager.num_available_blocks == sched_cfg.num_blocks
    assert engine.block_manager.prefix_cache_hit_rate > 0.0


def test_invalid_quantization_configs_and_roofline() -> None:
    with pytest.raises(ValueError):
        resolve_kv_cache_dtype("int4", torch.bfloat16)
    with pytest.raises(ValueError):
        PagedSchedulerConfig(kv_cache_dtype="fp4")
    with pytest.raises(ValueError):
        QwenForCausalLM.from_pretrained("/nonexistent", quantize="int4")
    with pytest.raises(ValueError):
        MinimalEngine.from_pretrained("/nonexistent", quantize="int4")
    with pytest.raises(ValueError):
        ContinuousEngine.from_pretrained("/nonexistent", quantize="int4")
    with pytest.raises(ValueError):
        PagedEngine.from_pretrained("/nonexistent", quantize="int4")
    with pytest.raises(ValueError):
        SpeculativeEngine.from_pretrained("/nonexistent", quantize="int4")

    cfg = PRESET_CONFIGS["qwen2.5-3b"]
    bf16_gb = weight_bytes(cfg, 2.0) / 1e9
    w4_gb = w4a16_weight_bytes(cfg, group_size=128, base_dtype_bytes=2.0) / 1e9
    assert 6.0 < bf16_gb < 6.3
    assert 1.9 < w4_gb < 2.2
    assert bf16_gb / w4_gb > 2.9


def test_w4a16_validation_guards_and_empty_n() -> None:
    w = torch.randn((32, 64), dtype=torch.float32)
    qw, sc = pack_w4a16_weight(w, group_size=32)
    x = torch.randn((4, 64), dtype=torch.float32)
    bias_ok = torch.randn((32,), dtype=torch.float32)

    with pytest.raises(ValueError):
        w4a16_linear(x, qw, sc, bias=bias_ok, group_size=64, use_triton=False)
    with pytest.raises(ValueError):
        w4a16_linear(x, qw, sc[:1], bias=bias_ok, group_size=32, use_triton=False)
    with pytest.raises(ValueError):
        w4a16_linear(torch.randn((4, 32)), qw, sc, group_size=32, use_triton=False)
    with pytest.raises(ValueError):
        w4a16_linear(x, qw, sc, bias=torch.randn((16,)), group_size=32, use_triton=False)
    with pytest.raises(ValueError):
        w4a16_linear(x, qw, sc, group_size=24, use_triton=False)
    with pytest.raises(ValueError):
        dequantize_w4a16_ref(qw, sc, group_size=64)
    with pytest.raises(ValueError):
        dequantize_w4a16_ref(qw.unsqueeze(0), sc, group_size=32)

    # n == 0 returns empty tensor without launching Triton or failing
    qw_empty = torch.empty((8, 0), dtype=torch.int32)
    sc_empty = torch.empty((2, 0), dtype=torch.float32)
    out_empty = w4a16_linear(x, qw_empty, sc_empty, group_size=32, use_triton=False)
    assert out_empty.shape == (4, 0)
    assert dequantize_w4a16_ref(qw_empty, sc_empty, group_size=32).shape == (64, 0)


def test_w4a16_group_size_8_path() -> None:
    torch.manual_seed(17)
    lin = nn.Linear(40, 50, bias=True)
    qlin = W4A16Linear.from_linear(lin, group_size=8)
    assert qlin.group_size == 8
    assert qlin.qweight.shape == (5, 50)
    assert qlin.scales.shape == (5, 50)

    x = torch.randn((3, 40), dtype=torch.float32)
    y_q = qlin(x, use_triton=False)
    y_fp = lin(x)
    assert y_q.shape == (3, 50)
    assert F.cosine_similarity(y_q.reshape(-1), y_fp.reshape(-1), dim=0).item() > 0.99


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_weight_memory_bytes_matches_roofline_exact(tie_word_embeddings: bool) -> None:
    cfg = ModelConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=256,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=True,
        head_dim=32,
        qk_norm=True,
    )
    model = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)
    expected = int(w4a16_weight_bytes(cfg, group_size=128, base_dtype_bytes=4.0))
    assert model.weight_memory_bytes() == expected


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "int8"])
def test_speculative_engine_w4a16_and_quantized_kv(kv_cache_dtype: str) -> None:
    torch.manual_seed(23)
    cfg = _tiny_config(qk_norm=False)
    target = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)
    draft = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)

    params = SamplingParams(max_new_tokens=10, temperature=0.0, ignore_eos=True)
    prompt = [2, 3, 4, 5, 2, 3, 4, 5]

    neural_engine = SpeculativeEngine(
        target_model=target,
        proposer=NeuralDraftProposer(
            draft_model=draft,
            max_seq_len=64,
            block_size=4,
            use_triton=False,
            use_cudagraph=False,
            kv_cache_dtype=kv_cache_dtype,
        ),
        num_speculative_tokens=3,
        max_seq_len=64,
        block_size=4,
        use_triton=False,
        use_cudagraph=False,
        kv_cache_dtype=kv_cache_dtype,
    )
    out_n = neural_engine.generate_ids(prompt, params=params)
    expected_dt = resolve_kv_cache_dtype(kv_cache_dtype, torch.float32)
    assert neural_engine.target.kv_cache.dtype == expected_dt
    assert neural_engine.proposer.runner.kv_cache.dtype == expected_dt  # type: ignore[attr-defined]
    assert len(out_n.output_ids) == 10

    ngram_engine = SpeculativeEngine(
        target_model=target,
        proposer=NgramDraftProposer(ngram_size=2),
        num_speculative_tokens=3,
        max_seq_len=64,
        block_size=4,
        use_triton=False,
        use_cudagraph=False,
        kv_cache_dtype=kv_cache_dtype,
    )
    out_g = ngram_engine.generate_ids(prompt, params=params)
    assert len(out_g.output_ids) == 10


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "int8"])
def test_server_health_and_completion_quantized(kv_cache_dtype: str) -> None:
    torch.manual_seed(31)
    cfg = ModelConfig(**{**_tiny_config().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)
    engine = PagedEngine(
        model=model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=32,
            max_model_len=64,
            block_size=4,
            num_blocks=32,
            use_triton=False,
            kv_cache_dtype=kv_cache_dtype,
        ),
    )
    app = create_app(engine, model_name="tiny-w4a16")

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                h = await client.get("/health")
                assert h.status_code == 200
                data = h.json()
                assert data["quantization"] == "w4a16"
                assert data["kv_cache_dtype"] == kv_cache_dtype

                resp = await client.post(
                    "/v1/completions",
                    json={"prompt_token_ids": [1, 2, 3, 4], "max_tokens": 4},
                )
                assert resp.status_code == 200
                assert resp.json()["usage"]["completion_tokens"] == 4

    asyncio.run(_run())


def test_quantized_kv_error_guards() -> None:
    with pytest.raises(ValueError):
        quantize_kv_tensor(torch.randn((2, 16), dtype=torch.float32), torch.float32)

    kv_q = PagedKVCache(1, 4, 2, 4, 16, torch.float32, "cpu", kv_cache_dtype="int8")
    kv_f = PagedKVCache(1, 4, 2, 4, 16, torch.float32, "cpu", kv_cache_dtype="auto")
    q = torch.randn((2, 4, 16), dtype=torch.float32)
    k = torch.randn((2, 2, 16), dtype=torch.float32)
    v = torch.randn((2, 2, 16), dtype=torch.float32)
    cos = torch.ones((2, 16), dtype=torch.float32)
    sin = torch.zeros((2, 16), dtype=torch.float32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    bt = torch.tensor([[0], [1]], dtype=torch.int32)
    ctxs = torch.tensor([2, 2], dtype=torch.int32)
    qs = torch.tensor([0, 1, 2], dtype=torch.int32)
    kvl = torch.tensor([1, 1], dtype=torch.int32)
    sp = torch.tensor([0, 0], dtype=torch.int32)
    bad_shape = torch.ones((4, 2, 2), dtype=torch.float32)
    bad_dtype = torch.ones((4, 2, 4), dtype=torch.bfloat16)

    for fn in (
        lambda ks, vs: fused_rope_and_kv_write_ref(
            q, k, v, cos, sin, kv_q.k_cache[0], kv_q.v_cache[0], slots, ks, vs
        ),
        lambda ks, vs: paged_decode_attention_ref(
            q, kv_q.k_cache[0], kv_q.v_cache[0], bt, ctxs, 0.25, ks, vs
        ),
        lambda ks, vs: paged_prefill_attention_ref(
            q, kv_q.k_cache[0], kv_q.v_cache[0], qs, kvl, sp, bt, 1, 0.25, ks, vs
        ),
    ):
        with pytest.raises(ValueError):
            fn(None, None)
        with pytest.raises(ValueError):
            fn(bad_shape, kv_q.v_scales[0])  # type: ignore[index]
        with pytest.raises(ValueError):
            fn(bad_dtype, kv_q.v_scales[0])  # type: ignore[index]

    # Mismatched k_cache.dtype vs v_cache.dtype
    with pytest.raises(ValueError):
        fused_rope_and_kv_write_ref(
            q, k, v, cos, sin, kv_q.k_cache[0], kv_f.v_cache[0], slots, kv_q.k_scales[0], None
        )
    with pytest.raises(ValueError):
        paged_decode_attention_ref(q, kv_q.k_cache[0], kv_f.v_cache[0], bt, ctxs, 0.25)
    with pytest.raises(ValueError):
        paged_prefill_attention_ref(q, kv_q.k_cache[0], kv_f.v_cache[0], qs, kvl, sp, bt, 1, 0.25)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "int8"])
def test_cudagraph_cpu_fallback_quantized_kv_and_continuous_w4a16(kv_cache_dtype: str) -> None:
    torch.manual_seed(53)
    cfg = _tiny_config(qk_norm=False)
    model = QwenForCausalLM(cfg).eval().quantize_w4a16(group_size=128)
    kv = PagedKVCache.from_config(
        cfg,
        num_blocks=8,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
        kv_cache_dtype=kv_cache_dtype,
    )
    runner = CUDAGraphRunner(model=model, kv_cache=kv, max_model_len=32, batch_sizes=(1, 2))
    out = runner.replay(
        input_ids=torch.tensor([1, 2], dtype=torch.long),
        position_ids=torch.tensor([0, 0], dtype=torch.long),
        slot_mapping=torch.tensor([0, 4], dtype=torch.int32),
        block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
        context_lens=torch.tensor([1, 1], dtype=torch.int32),
    )
    assert out.shape == (2, cfg.vocab_size)
    assert torch.isfinite(out).all()

    cont = ContinuousEngine(
        model=model,
        scheduler_config=SchedulerConfig(
            max_num_seqs=2, max_num_batched_tokens=16, max_model_len=32
        ),
    )
    cont.add_request([1, 2, 3, 4], SamplingParams(max_new_tokens=4, ignore_eos=True))
    done = cont.run_to_completion()
    assert len(done) == 1
    assert len(done[0].output_ids) == 4


@pytest.mark.parametrize("m", [128, 160])
@pytest.mark.parametrize("use_bias", [False, True])
def test_dequantize_w4a16_and_large_m_fallback(m: int, use_bias: bool) -> None:
    torch.manual_seed(61)
    lin = nn.Linear(128, 64, bias=use_bias)
    qlin = W4A16Linear.from_linear(lin, group_size=128)
    deq_pub = dequantize_w4a16(
        qlin.qweight, qlin.scales, group_size=128, out_dtype=torch.float32, use_triton=False
    )
    deq_ref = dequantize_w4a16_ref(
        qlin.qweight, qlin.scales, group_size=128, out_dtype=torch.float32
    )
    assert torch.equal(deq_pub, deq_ref)

    x = torch.randn((m, 128), dtype=torch.float32)
    y_q = qlin(x, use_triton=False)
    y_fp = lin(x)
    assert y_q.shape == (m, 64)
    assert F.cosine_similarity(y_q.reshape(-1), y_fp.reshape(-1), dim=0).item() > 0.99


def test_w4a16_magic_constant_bit_identities() -> None:
    nibbles = torch.arange(16, dtype=torch.int32)

    # BF16 bit-shift: ((q_u4 << 16) | 0x43000000) -> f32 - 136.0 has zero lower 16 bits.
    bf16_f32 = ((nibbles << 16) | 0x43000000).view(torch.float32) - 136.0
    bf16_bits = bf16_f32.view(torch.int32)
    assert torch.equal(bf16_bits & 0xFFFF, torch.zeros_like(bf16_bits))
    bf16_got = (bf16_bits >> 16).to(torch.int16).view(torch.bfloat16)
    bf16_exp = (nibbles - 8).to(torch.bfloat16)
    assert torch.equal(bf16_got.view(torch.int16), bf16_exp.view(torch.int16))

    # FP16 magic constant 0x6400 minus 1032.0 is bit-exact for all 16 nibbles.
    fp16_magic = (nibbles | 0x6400).to(torch.int16).view(torch.float16)
    fp16_got = fp16_magic - torch.tensor(1032.0, dtype=torch.float16)
    fp16_exp = (nibbles - 8).to(torch.float16)
    assert torch.equal(fp16_got.view(torch.int16), fp16_exp.view(torch.int16))

    # FP32 magic constant 0x43000000 minus 136.0 is bit-exact for all 16 nibbles.
    fp32_got = ((nibbles << 16) | 0x43000000).view(torch.float32) - 136.0
    fp32_exp = (nibbles - 8).to(torch.float32)
    assert torch.equal(fp32_got.view(torch.int32), fp32_exp.view(torch.int32))
