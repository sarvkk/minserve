from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from minserve.kernels import (
    TRITON_AVAILABLE,
    fused_add_rms_norm,
    fused_add_rms_norm_ref,
    fused_silu_mul,
    fused_silu_mul_ref,
    paged_decode_attention,
    paged_decode_attention_ref,
    paged_prefill_attention,
    paged_prefill_attention_ref,
    rms_norm,
    rms_norm_ref,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _median_ms(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    times: list[float] = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


@torch.inference_mode()
def verify_m6_kernels(device: torch.device) -> dict:
    if device.type != "cuda" or not TRITON_AVAILABLE:
        return {"skipped": True, "reason": "CUDA + Triton required"}

    checks: list[dict] = []
    block_size = 16

    def _record(name: str, tri: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float) -> None:
        max_diff = (tri - ref).abs().max().item() if tri.numel() > 0 else 0.0
        ok = bool(torch.isfinite(tri).all() and torch.allclose(tri, ref, rtol=rtol, atol=atol))
        checks.append({"name": name, "max_diff": max_diff, "passed": ok})
        if not ok:
            raise AssertionError(f"Parity failed for {name}: max_diff={max_diff}")

    # 1. rms_norm and fused_add_rms_norm (2D hidden & 3D QK-norm shapes)
    for dtype, rtol, atol in [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 2e-2),
    ]:
        for shape in [(1, 2048), (17, 2048), (64, 2560), (16, 16, 128), (5, 3, 64)]:
            torch.manual_seed(10 + len(shape) + shape[0])
            x = torch.randn(shape, dtype=dtype, device=device)
            r = torch.randn(shape, dtype=dtype, device=device)
            w = torch.randn(shape[-1], dtype=dtype, device=device)

            out_ref = rms_norm_ref(x, w, 1e-6)
            out_tri = rms_norm(x, w, 1e-6, use_triton=True)
            _record(f"rms_norm[{dtype}, {shape}]", out_tri, out_ref, rtol, atol)

            n_ref, res_ref = fused_add_rms_norm_ref(x, r, w, 1e-6)
            n_tri, res_tri = fused_add_rms_norm(x, r, w, 1e-6, use_triton=True)
            _record(f"fused_add_rms_norm_res[{dtype}, {shape}]", res_tri, res_ref, rtol, atol)
            _record(f"fused_add_rms_norm_out[{dtype}, {shape}]", n_tri, n_ref, rtol, atol)

    # 2. fused_silu_mul (Qwen2.5-3B 11008*2, non-multiple of 1024 tail check)
    for dtype, rtol, atol in [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 2e-2),
    ]:
        for shape in [(1, 22016), (32, 22016), (64, 19456), (7, 192 * 2)]:
            torch.manual_seed(20 + shape[0] + shape[-1])
            gu = torch.randn(shape, dtype=dtype, device=device)
            out_ref = fused_silu_mul_ref(gu)
            out_tri = fused_silu_mul(gu, use_triton=True)
            _record(f"fused_silu_mul[{dtype}, {shape}]", out_tri, out_ref, rtol, atol)

    # 3. GQA head-grouped Split-K paged_decode_attention across B=1..64, ctx=64,512,2048 + ctx=0
    shapes = [("qwen2.5-3b", 16, 2, 128), ("qwen3-4b", 32, 8, 128)]
    for label, h_q, h_kv, head_dim in shapes:
        scale = 1.0 / math.sqrt(head_dim)
        for dtype, rtol, atol in [
            (torch.float32, 1e-5, 1e-5),
            (torch.bfloat16, 2e-2, 2e-2),
        ]:
            for bsz in [1, 4, 8, 16, 32, 64]:
                for ctx_len in [64, 512, 2048]:
                    blocks_per_seq = math.ceil(ctx_len / block_size)
                    num_blocks = bsz * blocks_per_seq + 8
                    torch.manual_seed(100 + bsz + ctx_len + h_q)
                    q = torch.randn((bsz, h_q, head_dim), dtype=dtype, device=device)
                    kc = torch.randn(
                        (num_blocks, h_kv, block_size, head_dim), dtype=dtype, device=device
                    )
                    vc = torch.randn_like(kc)
                    perm = torch.randperm(num_blocks, device=device)[: bsz * blocks_per_seq]
                    bt = perm.view(bsz, blocks_per_seq).to(torch.int32)
                    ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)

                    out_ref = paged_decode_attention_ref(q, kc, vc, bt, ctxs, scale)
                    out_tri = paged_decode_attention(q, kc, vc, bt, ctxs, scale, use_triton=True)
                    _record(
                        f"paged_decode[{label}, {dtype}, B={bsz}, ctx={ctx_len}]",
                        out_tri,
                        out_ref,
                        rtol,
                        atol,
                    )

            # Sentinel ctx_len == 0 row (both Split-K and single-pass)
            for bsz in [1, 4, 32]:
                ctx_len = 64
                blocks_per_seq = math.ceil(ctx_len / block_size)
                num_blocks = bsz * blocks_per_seq + 4
                q = torch.randn((bsz, h_q, head_dim), dtype=dtype, device=device)
                kc = torch.randn(
                    (num_blocks, h_kv, block_size, head_dim), dtype=dtype, device=device
                )
                vc = torch.randn_like(kc)
                bt = torch.arange(bsz * blocks_per_seq, device=device, dtype=torch.int32).view(
                    bsz, blocks_per_seq
                )
                ctxs = torch.zeros((bsz,), dtype=torch.int32, device=device)
                if bsz > 1:
                    ctxs[0] = ctx_len
                    bt[-1].fill_(999_999)  # Ensure padded slot never dereferences block_table
                out_ref = paged_decode_attention_ref(q, kc, vc, bt, ctxs, scale)
                out_tri = paged_decode_attention(q, kc, vc, bt, ctxs, scale, use_triton=True)
                _record(
                    f"paged_decode_ctx0[{label}, {dtype}, B={bsz}]",
                    out_tri,
                    out_ref,
                    rtol,
                    atol,
                )

    # 4. Batched ragged paged_prefill_attention (full, chunked, prefix hit, multi-tile)
    for label, h_q, h_kv, head_dim in shapes:
        scale = 1.0 / math.sqrt(head_dim)
        for dtype, rtol, atol in [
            (torch.float32, 1e-5, 1e-5),
            (torch.bfloat16, 2e-2, 2e-2),
        ]:
            specs = [(0, 1), (0, 23), (0, 64), (16, 35), (256, 48), (12, 77)]
            total_blks = sum(math.ceil((sp + ql) / block_size) for sp, ql in specs) + 8
            torch.manual_seed(300 + h_q)
            kc = torch.zeros(
                (total_blks, h_kv, block_size, head_dim), dtype=dtype, device=device
            )
            vc = torch.zeros_like(kc)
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
                for pos in range(kl):
                    b_id = blks[pos // block_size]
                    off = pos % block_size
                    kc[b_id, :, off, :] = torch.randn((h_kv, head_dim), dtype=dtype, device=device)
                    vc[b_id, :, off, :] = torch.randn((h_kv, head_dim), dtype=dtype, device=device)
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

            out_ref = paged_prefill_attention_ref(
                q_all, kc, vc, qs_t, kvl_t, sp_t, bt_t, max_q, scale
            )
            out_tri = paged_prefill_attention(
                q_all, kc, vc, qs_t, kvl_t, sp_t, bt_t, max_q, scale, use_triton=True
            )
            _record(f"paged_prefill[{label}, {dtype}]", out_tri, out_ref, rtol, atol)

    # 5. Microbenchmarks (Qwen2.5-3B bf16)
    h_q, h_kv, head_dim = 16, 2, 128
    scale = 1.0 / math.sqrt(head_dim)
    microbench: dict[str, dict[str, float]] = {}

    for bsz, ctx_len in [(1, 2048), (16, 1024)]:
        blocks_per_seq = math.ceil(ctx_len / block_size)
        num_blocks = bsz * blocks_per_seq + 8
        q = torch.randn((bsz, h_q, head_dim), dtype=torch.bfloat16, device=device)
        kc = torch.randn(
            (num_blocks, h_kv, block_size, head_dim), dtype=torch.bfloat16, device=device
        )
        vc = torch.randn_like(kc)
        bt = (
            torch.randperm(num_blocks, device=device)[: bsz * blocks_per_seq]
            .view(bsz, blocks_per_seq)
            .to(torch.int32)
        )
        ctxs = torch.full((bsz,), ctx_len, dtype=torch.int32, device=device)
        tri_ms = _median_ms(
            functools.partial(
                paged_decode_attention, q, kc, vc, bt, ctxs, scale, use_triton=True
            ),
            device,
        )
        ref_ms = _median_ms(
            functools.partial(
                paged_decode_attention, q, kc, vc, bt, ctxs, scale, use_triton=False
            ),
            device,
        )
        microbench[f"decode_b{bsz}_ctx{ctx_len}"] = {
            "triton_ms": tri_ms,
            "pytorch_ref_ms": ref_ms,
            "speedup": ref_ms / max(tri_ms, 1e-9),
        }

    for key, n_seqs, sp, ql in [("prefill_b64_q64", 64, 0, 64), ("prefix32_s256_q36", 32, 256, 36)]:
        kl = sp + ql
        nb = math.ceil(kl / block_size)
        num_blocks = n_seqs * nb + 8
        q = torch.randn((n_seqs * ql, h_q, head_dim), dtype=torch.bfloat16, device=device)
        kc = torch.randn(
            (num_blocks, h_kv, block_size, head_dim), dtype=torch.bfloat16, device=device
        )
        vc = torch.randn_like(kc)
        bt = (
            torch.randperm(num_blocks, device=device)[: n_seqs * nb]
            .view(n_seqs, nb)
            .to(torch.int32)
        )
        qs = torch.arange(0, (n_seqs + 1) * ql, ql, dtype=torch.int32, device=device)
        kvl = torch.full((n_seqs,), kl, dtype=torch.int32, device=device)
        sps = torch.full((n_seqs,), sp, dtype=torch.int32, device=device)
        tri_ms = _median_ms(
            functools.partial(
                paged_prefill_attention, q, kc, vc, qs, kvl, sps, bt, ql, scale, use_triton=True
            ),
            device,
        )
        ref_ms = _median_ms(
            functools.partial(
                paged_prefill_attention, q, kc, vc, qs, kvl, sps, bt, ql, scale, use_triton=False
            ),
            device,
            warmup=3,
            iters=15,
        )
        microbench[key] = {
            "triton_ms": tri_ms,
            "pytorch_ref_ms": ref_ms,
            "speedup": ref_ms / max(tri_ms, 1e-9),
        }

    return {
        "skipped": False,
        "device": torch.cuda.get_device_name(device),
        "num_checks": len(checks),
        "all_passed": all(c["passed"] for c in checks),
        "max_diff_f32": max(c["max_diff"] for c in checks if "float32" in c["name"]),
        "max_diff_bf16": max(c["max_diff"] for c in checks if "bfloat16" in c["name"]),
        "microbench": microbench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark M6 fused Triton kernels.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    res = verify_m6_kernels(torch.device(args.device))
    print(json.dumps(res, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
