from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from minserve.engine import PagedEngine
from minserve.kernels import (
    TRITON_AVAILABLE,
    check_fp8_triton_support,
    dequantize_w4a16,
    dequantize_w4a16_ref,
    fused_rope_and_kv_write,
    fused_rope_and_kv_write_ref,
    pack_w4a16_weight,
    paged_decode_attention,
    paged_decode_attention_ref,
    paged_prefill_attention,
    paged_prefill_attention_ref,
    w4a16_linear,
    w4a16_linear_ref,
)
from minserve.kv_cache import PagedKVCache
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _median_ms(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
    flush_buf: torch.Tensor | None = None,
) -> float:
    times: list[float] = []
    if device.type == "cuda":
        capture_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                fn()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            fn()
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            with torch.cuda.stream(capture_stream):
                if flush_buf is not None:
                    flush_buf.zero_()
                start.record(capture_stream)
                graph.replay()
                end.record(capture_stream)
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end))
        del graph
        torch.cuda.synchronize(device)
    else:
        for _ in range(warmup):
            fn()
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


@torch.inference_mode()
def verify_m7_kernels(device: torch.device) -> dict:
    if device.type != "cuda" or not TRITON_AVAILABLE:
        return {"skipped": True, "reason": "CUDA + Triton required"}

    cap = torch.cuda.get_device_capability(device)
    supports_fp8 = cap >= (8, 9)
    checks: list[dict] = []

    def _record(name: str, tri: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float) -> None:
        max_diff = (tri.float() - ref.float()).abs().max().item() if tri.numel() > 0 else 0.0
        ok = bool(
            torch.isfinite(tri.float()).all()
            and torch.allclose(tri.float(), ref.float(), rtol=rtol, atol=atol)
        )
        checks.append({"name": name, "max_diff": max_diff, "passed": ok})
        if not ok:
            raise AssertionError(f"Parity failed for {name}: max_diff={max_diff}")

    def _record_kv_ulp(
        name: str, tri: torch.Tensor, ref: torch.Tensor, kv_dtype_name: str
    ) -> None:
        if kv_dtype_name == "int8":
            max_ulp = int((tri.to(torch.int32) - ref.to(torch.int32)).abs().max().item())
        else:
            tu = tri.view(torch.uint8).to(torch.int32)
            ru = ref.view(torch.uint8).to(torch.int32)
            ts = torch.where((tu & 0x80) != 0, -(tu & 0x7F), tu & 0x7F)
            rs = torch.where((ru & 0x80) != 0, -(ru & 0x7F), ru & 0x7F)
            max_ulp = int((ts - rs).abs().max().item())
        ok = max_ulp <= 1
        checks.append({"name": name, "max_diff": float(max_ulp), "is_ulp": True, "passed": ok})
        if not ok:
            raise AssertionError(f"Parity failed for {name}: max_ulp={max_ulp}")

    # 1. W4A16 Triton vs PyTorch ref across M=0..128, Qwen2.5-3B shapes + K=96 + group_size
    shapes = [
        ("qkv_proj", 2048, 2560, True, 128),
        ("o_proj", 2048, 2048, False, 128),
        ("gate_up_proj", 2048, 22016, False, 128),
        ("down_proj", 11008, 2048, False, 128),
        ("tail_k96_g16", 96, 128, True, 16),
        ("tail_k256_g64", 256, 192, False, 64),
        ("tail_k40_n50_g8", 40, 50, True, 8),
        ("tail_k88_n100_g8", 88, 100, False, 8),
    ]
    for dtype, rtol, atol in [
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 3e-2, 5e-2),
    ]:
        for label, k, n, use_bias, group_size in shapes:
            torch.manual_seed(100 + k + n + group_size)
            w = torch.randn((n, k), dtype=dtype, device=device) * (k**-0.5)
            qw, sc = pack_w4a16_weight(w, group_size=group_size)
            deq_ref = dequantize_w4a16_ref(qw, sc, group_size=group_size, out_dtype=dtype)
            deq_tri = dequantize_w4a16(
                qw, sc, group_size=group_size, out_dtype=dtype, use_triton=True
            )
            _record(
                f"dequant_w4a16[{label}, {dtype}, g={group_size}]",
                deq_tri,
                deq_ref,
                rtol,
                atol,
            )
            bias = torch.randn((n,), dtype=dtype, device=device) * 0.05 if use_bias else None
            if label == "qkv_proj":
                m_list = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
            elif label == "down_proj":
                m_list = [1, 4, 16, 64, 256]
            else:
                m_list = [1, 4, 16, 64]
            for m in m_list:
                x = torch.randn((m, k), dtype=dtype, device=device)
                ref = w4a16_linear_ref(x, qw, sc, bias=bias, group_size=group_size)
                tri = w4a16_linear(x, qw, sc, bias=bias, group_size=group_size, use_triton=True)
                _record(f"w4a16[{label}, {dtype}, M={m}, g={group_size}]", tri, ref, rtol, atol)

    # Also verify the native FP16 magic-constant (0x6400) path.
    fp16_cases = [
        ("qkv_proj", 2048, 2560, True, 128, [0, 1, 16, 64, 128]),
        ("down_proj", 11008, 2048, False, 128, [1, 16, 64, 256]),
        ("tail_k40_n50_g8", 40, 50, True, 8, [1, 16]),
    ]
    for label, k, n, use_bias, group_size, m_list in fp16_cases:
        torch.manual_seed(500 + k + n + group_size)
        w = torch.randn((n, k), dtype=torch.float16, device=device) * (k**-0.5)
        qw, sc = pack_w4a16_weight(w, group_size=group_size)
        deq_ref = dequantize_w4a16_ref(qw, sc, group_size=group_size, out_dtype=torch.float16)
        deq_tri = dequantize_w4a16(
            qw, sc, group_size=group_size, out_dtype=torch.float16, use_triton=True
        )
        _record(
            f"dequant_w4a16[{label}, {torch.float16}, g={group_size}]",
            deq_tri,
            deq_ref,
            2e-2,
            2e-2,
        )
        bias = torch.randn((n,), dtype=torch.float16, device=device) * 0.05 if use_bias else None
        for m in m_list:
            x = torch.randn((m, k), dtype=torch.float16, device=device)
            ref = w4a16_linear_ref(x, qw, sc, bias=bias, group_size=group_size)
            tri = w4a16_linear(x, qw, sc, bias=bias, group_size=group_size, use_triton=True)
            _record(
                f"w4a16[{label}, {torch.float16}, M={m}, g={group_size}]",
                tri,
                ref,
                2e-2,
                2e-2,
            )

    # 2. Quantized KV cache parity (int8 always; fp8 on sm >= 8.9 else capability guard test)
    kv_modes = ["int8", "fp8"] if supports_fp8 else ["int8"]
    fp8_guard_verified = False
    if not supports_fp8:
        check_fp8_triton_support_failed = False
        try:
            check_fp8_triton_support(device)
        except RuntimeError:
            check_fp8_triton_support_failed = True
        if not check_fp8_triton_support_failed:
            raise AssertionError("Expected RuntimeError for FP8 Triton on sm < 8.9")

        g_kv = PagedKVCache(1, 2, 2, 16, 128, torch.bfloat16, device, kv_cache_dtype="fp8")
        assert g_kv.k_scales is not None and g_kv.v_scales is not None
        g_q = torch.zeros((1, 4, 128), dtype=torch.bfloat16, device=device)
        g_k = torch.zeros((1, 2, 128), dtype=torch.bfloat16, device=device)
        g_v = torch.zeros((1, 2, 128), dtype=torch.bfloat16, device=device)
        g_cos = torch.ones((1, 128), dtype=torch.bfloat16, device=device)
        g_sin = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
        g_slots = torch.tensor([0], dtype=torch.int32, device=device)
        g_bt = torch.tensor([[0]], dtype=torch.int32, device=device)
        g_ctx = torch.tensor([1], dtype=torch.int32, device=device)
        g_qs = torch.tensor([0, 1], dtype=torch.int32, device=device)
        g_sp = torch.tensor([0], dtype=torch.int32, device=device)
        for label_fn, fn in [
            (
                "fused_rope_and_kv_write",
                lambda: fused_rope_and_kv_write(
                    g_q,
                    g_k,
                    g_v,
                    g_cos,
                    g_sin,
                    g_kv.k_cache[0],
                    g_kv.v_cache[0],
                    g_slots,
                    use_triton=True,
                    k_scales=g_kv.k_scales[0],
                    v_scales=g_kv.v_scales[0],
                ),
            ),
            (
                "paged_decode_attention",
                lambda: paged_decode_attention(
                    g_q,
                    g_kv.k_cache[0],
                    g_kv.v_cache[0],
                    g_bt,
                    g_ctx,
                    1.0 / math.sqrt(128),
                    use_triton=True,
                    k_scales=g_kv.k_scales[0],
                    v_scales=g_kv.v_scales[0],
                ),
            ),
            (
                "paged_prefill_attention",
                lambda: paged_prefill_attention(
                    g_q,
                    g_kv.k_cache[0],
                    g_kv.v_cache[0],
                    g_qs,
                    g_ctx,
                    g_sp,
                    g_bt,
                    1,
                    1.0 / math.sqrt(128),
                    use_triton=True,
                    k_scales=g_kv.k_scales[0],
                    v_scales=g_kv.v_scales[0],
                ),
            ),
        ]:
            try:
                fn()
            except RuntimeError:
                continue
            raise AssertionError(f"Expected RuntimeError from {label_fn} for FP8 on sm < 8.9")
        fp8_guard_verified = True

    block_size, h_q, h_kv, head_dim = 16, 16, 2, 128
    scale = 1.0 / math.sqrt(head_dim)
    for kv_dtype_name in kv_modes:
        for dtype, rtol, atol in [
            (torch.float32, 1e-4, 1e-4),
            (torch.bfloat16, 2e-2, 2e-2),
        ]:
            # fused_rope_and_kv_write (including slot=-1 sentinel)
            t = 19
            num_blocks = 8
            torch.manual_seed(200 + t)
            q = torch.randn((t, h_q, head_dim), dtype=dtype, device=device)
            k = torch.randn((t, h_kv, head_dim), dtype=dtype, device=device)
            v = torch.randn((t, h_kv, head_dim), dtype=dtype, device=device)
            cos = torch.randn((t, head_dim), dtype=dtype, device=device)
            sin = torch.randn((t, head_dim), dtype=dtype, device=device)
            slots = torch.tensor(
                [0, 1, -1, 16, 17, 32, 33, 48, 49, 2, 3, -1, 5, 6, 7, 8, 9, 10, 11],
                dtype=torch.int32,
                device=device,
            )

            kv_ref = PagedKVCache(
                1,
                num_blocks,
                h_kv,
                block_size,
                head_dim,
                dtype,
                device,
                kv_cache_dtype=kv_dtype_name,
            )
            kv_tri = PagedKVCache(
                1,
                num_blocks,
                h_kv,
                block_size,
                head_dim,
                dtype,
                device,
                kv_cache_dtype=kv_dtype_name,
            )
            kv_ref.k_cache[0].zero_()
            kv_ref.v_cache[0].zero_()
            kv_tri.k_cache[0].zero_()
            kv_tri.v_cache[0].zero_()
            assert kv_ref.k_scales is not None and kv_ref.v_scales is not None
            assert kv_tri.k_scales is not None and kv_tri.v_scales is not None

            q_ref = fused_rope_and_kv_write_ref(
                q,
                k,
                v,
                cos,
                sin,
                kv_ref.k_cache[0],
                kv_ref.v_cache[0],
                slots,
                kv_ref.k_scales[0],
                kv_ref.v_scales[0],
            )
            q_tri = fused_rope_and_kv_write(
                q,
                k,
                v,
                cos,
                sin,
                kv_tri.k_cache[0],
                kv_tri.v_cache[0],
                slots,
                use_triton=True,
                k_scales=kv_tri.k_scales[0],
                v_scales=kv_tri.v_scales[0],
            )
            _record(f"rope_kv_q[{kv_dtype_name}, {dtype}]", q_tri, q_ref, rtol, atol)
            _record(
                f"rope_kv_ks[{kv_dtype_name}, {dtype}]",
                kv_tri.k_scales[0],
                kv_ref.k_scales[0],
                1e-4,
                1e-5,
            )
            _record(
                f"rope_kv_vs[{kv_dtype_name}, {dtype}]",
                kv_tri.v_scales[0],
                kv_ref.v_scales[0],
                1e-4,
                1e-5,
            )
            _record_kv_ulp(
                f"rope_kv_k[{kv_dtype_name}, {dtype}]",
                kv_tri.k_cache[0],
                kv_ref.k_cache[0],
                kv_dtype_name,
            )
            _record_kv_ulp(
                f"rope_kv_v[{kv_dtype_name}, {dtype}]",
                kv_tri.v_cache[0],
                kv_ref.v_cache[0],
                kv_dtype_name,
            )

            # paged_decode_attention across B=1,4,16,32 and ctx=64,512,2048 + ctx=0 sentinel
            for bsz in [1, 4, 16, 32]:
                for ctx_len in [64, 512, 2048]:
                    blocks_per_seq = math.ceil(ctx_len / block_size)
                    nb = bsz * blocks_per_seq + 4
                    torch.manual_seed(300 + bsz + ctx_len)
                    q_d = torch.randn((bsz, h_q, head_dim), dtype=dtype, device=device)
                    k_src = torch.randn(
                        (nb, h_kv, block_size, head_dim), dtype=dtype, device=device
                    )
                    v_src = torch.randn(
                        (nb, h_kv, block_size, head_dim), dtype=dtype, device=device
                    )
                    kv_c = PagedKVCache(
                        1,
                        nb,
                        h_kv,
                        block_size,
                        head_dim,
                        dtype,
                        device,
                        kv_cache_dtype=kv_dtype_name,
                    )
                    assert kv_c.k_scales is not None and kv_c.v_scales is not None
                    slot_all = torch.arange(nb * block_size, dtype=torch.int32, device=device)
                    kv_c.write_tokens(
                        0,
                        k_src.permute(0, 2, 1, 3).reshape(-1, h_kv, head_dim),
                        v_src.permute(0, 2, 1, 3).reshape(-1, h_kv, head_dim),
                        slot_all,
                    )
                    bt = (
                        torch.randperm(nb, device=device)[: bsz * blocks_per_seq]
                        .view(bsz, blocks_per_seq)
                        .to(torch.int32)
                    )
                    ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)
                    if bsz >= 4:
                        ctxs[-1] = 0
                        bt[-1].fill_(999_999)
                    out_ref = paged_decode_attention_ref(
                        q_d,
                        kv_c.k_cache[0],
                        kv_c.v_cache[0],
                        bt,
                        ctxs,
                        scale,
                        kv_c.k_scales[0],
                        kv_c.v_scales[0],
                    )
                    out_tri = paged_decode_attention(
                        q_d,
                        kv_c.k_cache[0],
                        kv_c.v_cache[0],
                        bt,
                        ctxs,
                        scale,
                        use_triton=True,
                        k_scales=kv_c.k_scales[0],
                        v_scales=kv_c.v_scales[0],
                    )
                    _record(
                        f"decode[{kv_dtype_name}, {dtype}, B={bsz}, ctx={ctx_len}]",
                        out_tri,
                        out_ref,
                        rtol,
                        atol,
                    )

            # paged_prefill_attention ragged
            specs = [(0, 1), (0, 33), (16, 48), (128, 37)]
            total_blks = sum(math.ceil((sp + ql) / block_size) for sp, ql in specs) + 4
            torch.manual_seed(400)
            kv_p = PagedKVCache(
                1,
                total_blks,
                h_kv,
                block_size,
                head_dim,
                dtype,
                device,
                kv_cache_dtype=kv_dtype_name,
            )
            assert kv_p.k_scales is not None and kv_p.v_scales is not None
            perm = torch.randperm(total_blks, device=device).tolist()
            cursor = 0
            q_chunks: list[torch.Tensor] = []
            q_starts = [0]
            kv_lens: list[int] = []
            start_pos: list[int] = []
            bt_rows: list[list[int]] = []
            for sp, ql in specs:
                kl = sp + ql
                nb = math.ceil(kl / block_size)
                blks = perm[cursor : cursor + nb]
                cursor += nb
                slots_seq = torch.tensor(
                    [
                        blks[pos // block_size] * block_size + (pos % block_size)
                        for pos in range(kl)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                kv_p.write_tokens(
                    0,
                    torch.randn((kl, h_kv, head_dim), dtype=dtype, device=device),
                    torch.randn((kl, h_kv, head_dim), dtype=dtype, device=device),
                    slots_seq,
                )
                q_chunks.append(torch.randn((ql, h_q, head_dim), dtype=dtype, device=device))
                q_starts.append(q_starts[-1] + ql)
                kv_lens.append(kl)
                start_pos.append(sp)
                bt_rows.append(blks)

            max_blks = max(len(r) for r in bt_rows)
            bt_t = torch.tensor(
                [r + [0] * (max_blks - len(r)) for r in bt_rows], dtype=torch.int32, device=device
            )
            q_all = torch.cat(q_chunks, dim=0)
            qs_t = torch.tensor(q_starts, dtype=torch.int32, device=device)
            kvl_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
            sp_t = torch.tensor(start_pos, dtype=torch.int32, device=device)
            max_q = max(ql for _, ql in specs)
            pre_ref = paged_prefill_attention_ref(
                q_all,
                kv_p.k_cache[0],
                kv_p.v_cache[0],
                qs_t,
                kvl_t,
                sp_t,
                bt_t,
                max_q,
                scale,
                kv_p.k_scales[0],
                kv_p.v_scales[0],
            )
            pre_tri = paged_prefill_attention(
                q_all,
                kv_p.k_cache[0],
                kv_p.v_cache[0],
                qs_t,
                kvl_t,
                sp_t,
                bt_t,
                max_q,
                scale,
                use_triton=True,
                k_scales=kv_p.k_scales[0],
                v_scales=kv_p.v_scales[0],
            )
            _record(f"prefill[{kv_dtype_name}, {dtype}]", pre_tri, pre_ref, rtol, atol)

    # 3. Microbenchmarks: W4A16 Triton vs bf16 F.linear & bf16 vs int8/fp8 decode attention
    flush_buf = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=device)
    linear_bench: dict[str, dict[str, float]] = {}
    for label, k, n in [
        ("qkv_proj", 2048, 2560),
        ("o_proj", 2048, 2048),
        ("gate_up_proj", 2048, 22016),
        ("down_proj", 11008, 2048),
    ]:
        w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * (k**-0.5)
        qw, sc = pack_w4a16_weight(w, group_size=128)
        for m in [1, 4, 16, 64, 512]:
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            tri_ms = _median_ms(
                functools.partial(w4a16_linear, x, qw, sc, None, 128, True),
                device,
                flush_buf=flush_buf,
            )
            bf_ms = _median_ms(
                functools.partial(F.linear, x, w, None),
                device,
                flush_buf=flush_buf,
            )
            linear_bench[f"{label}_m{m}"] = {
                "w4a16_ms": tri_ms,
                "bf16_ms": bf_ms,
                "speedup": bf_ms / max(tri_ms, 1e-9),
            }

    kv_bench: dict[str, dict[str, float]] = {}
    for bsz, ctx_len in [(1, 2048), (16, 2048)]:
        blocks_per_seq = math.ceil(ctx_len / block_size)
        nb = bsz * blocks_per_seq + 4
        q_d = torch.randn((bsz, h_q, head_dim), dtype=torch.bfloat16, device=device)
        bt = (
            torch.randperm(nb, device=device)[: bsz * blocks_per_seq]
            .view(bsz, blocks_per_seq)
            .to(torch.int32)
        )
        ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)
        k_src = torch.randn((nb, h_kv, block_size, head_dim), dtype=torch.bfloat16, device=device)
        v_src = torch.randn((nb, h_kv, block_size, head_dim), dtype=torch.bfloat16, device=device)
        slot_all = torch.arange(nb * block_size, dtype=torch.int32, device=device)
        row_res: dict[str, float] = {}
        for mode in ["auto", *kv_modes]:
            kv_c = PagedKVCache(
                1, nb, h_kv, block_size, head_dim, torch.bfloat16, device, kv_cache_dtype=mode
            )
            kv_c.write_tokens(
                0,
                k_src.permute(0, 2, 1, 3).reshape(-1, h_kv, head_dim),
                v_src.permute(0, 2, 1, 3).reshape(-1, h_kv, head_dim),
                slot_all,
            )
            ms = _median_ms(
                functools.partial(
                    paged_decode_attention,
                    q_d,
                    kv_c.k_cache[0],
                    kv_c.v_cache[0],
                    bt,
                    ctxs,
                    scale,
                    True,
                    kv_c.k_scales[0] if kv_c.k_scales is not None else None,
                    kv_c.v_scales[0] if kv_c.v_scales is not None else None,
                ),
                device,
                flush_buf=flush_buf,
            )
            row_res[f"{mode}_ms"] = ms
        kv_bench[f"decode_b{bsz}_ctx{ctx_len}"] = row_res

    del flush_buf
    torch.cuda.empty_cache()

    return {
        "skipped": False,
        "device": torch.cuda.get_device_name(device),
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "supports_fp8_triton": supports_fp8,
        "fp8_guard_verified": fp8_guard_verified,
        "num_checks": len(checks),
        "all_passed": all(c["passed"] for c in checks),
        "max_diff_f32": max(
            c["max_diff"] for c in checks if "float32" in c["name"] and not c.get("is_ulp")
        ),
        "max_diff_bf16": max(
            c["max_diff"] for c in checks if "bfloat16" in c["name"] and not c.get("is_ulp")
        ),
        "max_kv_ulp_diff": max(
            (int(c["max_diff"]) for c in checks if c.get("is_ulp")), default=0
        ),
        "linear_bench": linear_bench,
        "kv_bench": kv_bench,
    }


def _make_prompts(bsz: int, prompt_len: int, vocab_size: int = 151_936) -> list[list[int]]:
    lo = 100
    span = vocab_size - 200
    return [[lo + ((idx * 53 + j * 7) % span) for j in range(prompt_len)] for idx in range(bsz)]


def _bench_engine_case(
    engine: PagedEngine,
    prompts: list[list[int]],
    decode_tokens: int,
    warmup: int = 1,
    runs: int = 2,
) -> dict[str, float]:
    bsz = len(prompts)

    def _once() -> tuple[float, float, float, int, int]:
        engine.step_history.clear()
        engine.scheduler.finished.clear()
        engine.block_manager.prefix_cache_hits_tokens = 0
        engine.block_manager.prefix_cache_queries_tokens = 0
        for p in prompts:
            engine.add_request(
                p,
                SamplingParams(max_new_tokens=decode_tokens, temperature=0.0, ignore_eos=True),
            )
        _sync(engine.device)
        t0 = time.perf_counter()
        finished = engine.run_to_completion()
        _sync(engine.device)
        e2e_s = time.perf_counter() - t0
        assert len(finished) == bsz

        prefill_s = sum(s.step_time_s for s in engine.step_history if s.num_prefill_seqs > 0)
        pure_dec = [s for s in engine.step_history if s.num_prefill_seqs == 0]
        decode_s = sum(s.step_time_s for s in pure_dec)
        dec_out = sum(s.num_decode_seqs for s in pure_dec)
        return e2e_s, prefill_s, decode_s, dec_out, len(pure_dec)

    for _ in range(warmup):
        _once()
    samples = [_once() for _ in range(runs)]
    samples.sort(key=lambda r: r[0])
    e2e_s, prefill_s, decode_s, dec_out, dec_steps = samples[len(samples) // 2]
    total_out = bsz * decode_tokens
    return {
        "e2e_s": e2e_s,
        "prefill_time_s": prefill_s,
        "decode_time_s": decode_s,
        "e2e_tok_s": total_out / max(e2e_s, 1e-9),
        "decode_tok_s": dec_out / max(decode_s, 1e-9),
        "tpot_ms": (decode_s / max(dec_steps, 1)) * 1e3,
    }


@torch.inference_mode()
def run_model_benchmarks(
    model_id: str,
    device: torch.device,
    batches: list[int],
    prompt_len: int,
    decode_tokens: int,
    long_bsz: int,
    long_prompt_len: int,
) -> dict:
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    supports_fp8 = cap >= (8, 9)
    configs: list[tuple[str, str | None, str]] = [
        ("bf16", None, "auto"),
        ("w4a16_bf16kv", "w4a16", "auto"),
        ("w4a16_int8kv", "w4a16", "int8"),
    ]
    if supports_fp8:
        configs.append(("w4a16_fp8kv", "w4a16", "fp8"))

    sanity_prompt = (
        "<|im_start|>user\n"
        "Explain why LLM single-request decode is memory-bandwidth bound "
        "in two concise sentences.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    results: dict[str, dict] = {}
    bf16_baseline: dict[str, float] = {}

    for label, quantize, kv_dtype in configs:
        print(f"=== Running {label} (quantize={quantize}, kv={kv_dtype}) ===", flush=True)
        max_bsz = max(max(batches), long_bsz)
        max_model_len = max(prompt_len, long_prompt_len) + decode_tokens + 64
        num_blocks = (
            max(
                max(batches) * math.ceil((prompt_len + decode_tokens) / 16),
                long_bsz * math.ceil((long_prompt_len + decode_tokens) / 16),
            )
            + 32
        )

        sched_cfg = PagedSchedulerConfig(
            max_num_seqs=max_bsz,
            max_num_batched_tokens=max(512, max_bsz * 64),
            max_model_len=max_model_len,
            block_size=16,
            num_blocks=num_blocks,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=tuple(sorted(set([*batches, long_bsz]))),
            kv_cache_dtype=kv_dtype,
        )
        engine = PagedEngine.from_pretrained(
            model_id,
            scheduler_config=sched_cfg,
            dtype=torch.bfloat16,
            device=device,
            quantize=quantize,
            w4a16_group_size=128,
        )
        weight_gb = engine.model.weight_memory_bytes() / 1e9
        kv_gb = engine.kv_cache.memory_bytes() / 1e9

        batch_res: dict[str, dict[str, float]] = {}
        for b in batches:
            prompts = _make_prompts(b, prompt_len, engine.model.config.vocab_size)
            row = _bench_engine_case(engine, prompts, decode_tokens)
            if label == "bf16":
                bf16_baseline[f"b{b}"] = row["e2e_tok_s"]
            row["speedup_vs_bf16"] = row["e2e_tok_s"] / max(
                bf16_baseline.get(f"b{b}", row["e2e_tok_s"]), 1e-9
            )
            batch_res[f"b{b}"] = row
            print(
                f"  B={b:2d}: e2e={row['e2e_tok_s']:7.1f} tok/s  "
                f"decode={row['decode_tok_s']:7.1f} tok/s  "
                f"tpot={row['tpot_ms']:5.2f} ms  ({row['speedup_vs_bf16']:.2f}x)",
                flush=True,
            )

        long_prompts = _make_prompts(long_bsz, long_prompt_len, engine.model.config.vocab_size)
        long_row = _bench_engine_case(engine, long_prompts, decode_tokens, warmup=1, runs=2)
        long_key = f"long_b{long_bsz}_p{long_prompt_len}"
        if label == "bf16":
            bf16_baseline[long_key] = long_row["e2e_tok_s"]
        long_row["speedup_vs_bf16"] = long_row["e2e_tok_s"] / max(
            bf16_baseline.get(long_key, long_row["e2e_tok_s"]), 1e-9
        )
        batch_res[long_key] = long_row
        print(
            f"  {long_key}: e2e={long_row['e2e_tok_s']:7.1f} tok/s  "
            f"decode={long_row['decode_tok_s']:7.1f} tok/s  "
            f"tpot={long_row['tpot_ms']:5.2f} ms  ({long_row['speedup_vs_bf16']:.2f}x)",
            flush=True,
        )

        # Sanity text check
        seq = engine.add_prompt(
            sanity_prompt,
            SamplingParams(max_new_tokens=64, temperature=0.0, ignore_eos=False),
        )
        engine.run_to_completion()
        sanity_text = (
            engine.tokenizer.decode(seq.output_ids, skip_special_tokens=True)
            if engine.tokenizer is not None
            else str(seq.output_ids)
        )
        print(f"  sanity: {sanity_text[:180]!r}", flush=True)

        results[label] = {
            "quantize": quantize,
            "kv_cache_dtype": kv_dtype,
            "weight_gb": weight_gb,
            "kv_gb": kv_gb,
            "benchmarks": batch_res,
            "sanity_text": sanity_text,
        }

        del engine
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "long_bsz": long_bsz,
        "long_prompt_len": long_prompt_len,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark M7 W4A16 + FP8/INT8 KV.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument("--batches", default="1,4,8,16,32")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--long-bsz", type=int, default=16)
    parser.add_argument("--long-prompt-len", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    kernel_res = verify_m7_kernels(device)
    print(json.dumps({"kernels_summary": kernel_res}, indent=2), flush=True)
    payload: dict[str, Any] = {"kernels": kernel_res}
    if args.run_model:
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        payload["model"] = run_model_benchmarks(
            model_id=args.model,
            device=device,
            batches=batches,
            prompt_len=args.prompt_len,
            decode_tokens=args.decode_tokens,
            long_bsz=args.long_bsz,
            long_prompt_len=args.long_prompt_len,
        )

    text = json.dumps(payload, indent=2)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
