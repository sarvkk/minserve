from __future__ import annotations

import torch
import torch.nn as nn

from minserve.kernels.paged_ops import TRITON_AVAILABLE

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
else:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def resolve_group_size(in_features: int, group_size: int = 128) -> int:
    """Resolve a valid power-of-2 INT4 quantization group size dividing in_features."""
    if in_features <= 0 or in_features % 8 != 0:
        raise ValueError(f"in_features must be a positive multiple of 8, got {in_features}")
    if group_size < 8 or group_size % 8 != 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"group_size must be a power of 2 and >= 8, got {group_size}")
    if in_features % group_size == 0:
        return group_size
    g = min(group_size, in_features)
    g = 1 << (g.bit_length() - 1)
    while g >= 8:
        if in_features % g == 0:
            return g
        g //= 2
    raise ValueError(
        f"Could not find a power-of-2 group_size >= 8 dividing in_features={in_features}"
    )


def pack_w4a16_weight(
    weight: torch.Tensor,
    group_size: int = 128,
    scale_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an (N, K) float weight into transposed N-contiguous INT4 (K//8, N) + scales.

    Uses symmetric unsigned-offset encoding: q_u4 = round(w / scale).clamp(-8, 7) + 8.
    Packing uses bitwise_or to avoid signed int32 bit-31 overflow.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor (N, K), got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % 8 != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by 8")
    if group_size < 8 or group_size % 8 != 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"group_size must be a power of 2 and >= 8, got {group_size}")
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})"
        )

    out_scale_dtype = scale_dtype if scale_dtype is not None else weight.dtype
    min_scale = 1e-5 if out_scale_dtype == torch.float16 else 1e-8

    w_kn = weight.detach().to(torch.float32).t().contiguous()
    w_g = w_kn.reshape(in_features // group_size, group_size, out_features)
    amax = w_g.abs().amax(dim=1)
    scales = (amax / 7.0).clamp(min=min_scale).to(out_scale_dtype).contiguous()
    scale_f = scales.to(torch.float32)

    q_u4 = (
        (torch.round(w_g / scale_f.unsqueeze(1)).clamp(-8.0, 7.0) + 8.0)
        .to(torch.int32)
        .reshape(in_features // 8, 8, out_features)
    )
    qweight = torch.zeros((in_features // 8, out_features), dtype=torch.int32, device=w_kn.device)
    for i in range(8):
        qweight = torch.bitwise_or(qweight, q_u4[:, i, :] << (4 * i))
    return qweight.contiguous(), scales


def _validate_w4a16_inputs(
    k: int,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
) -> int:
    """Validate W4A16 shapes and group_size with zero host sync (CUDA-Graph-safe)."""
    if qweight.ndim != 2:
        raise ValueError(f"Expected 2D qweight (K//8, N), got shape {tuple(qweight.shape)}")
    if scales.ndim != 2:
        raise ValueError(f"Expected 2D scales (K//G, N), got shape {tuple(scales.shape)}")
    if group_size < 8 or group_size % 8 != 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"group_size must be a power of 2 and >= 8, got {group_size}")
    if qweight.shape[0] * 8 != k:
        raise ValueError(
            f"qweight.shape[0] * 8 ({qweight.shape[0] * 8}) must equal in_features ({k})"
        )
    if k % group_size != 0:
        raise ValueError(f"in_features ({k}) must be divisible by group_size ({group_size})")
    n = qweight.shape[1]
    expected_groups = k // group_size
    if scales.shape != (expected_groups, n):
        raise ValueError(
            f"Expected scales shape ({expected_groups}, {n}), got {tuple(scales.shape)}"
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != n):
        raise ValueError(f"Expected 1D bias of length {n}, got shape {tuple(bias.shape)}")
    return n


def dequantize_w4a16_ref(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed (K//8, N) INT4 weights + (K//G, N) scales into (K, N)."""
    if qweight.ndim != 2:
        raise ValueError(f"Expected 2D qweight (K//8, N), got shape {tuple(qweight.shape)}")
    k_pack, n = qweight.shape
    k = k_pack * 8
    _validate_w4a16_inputs(k, qweight, scales, bias=None, group_size=group_size)
    if k == 0 or n == 0:
        return torch.empty((k, n), dtype=out_dtype, device=qweight.device)
    shifts = torch.arange(8, dtype=torch.int32, device=qweight.device).view(1, 8, 1) * 4
    unpacked = (((qweight.unsqueeze(1) >> shifts) & 0xF) - 8).reshape(k, n)
    scales_expanded = scales.to(torch.float32).repeat_interleave(group_size, dim=0)
    return (unpacked.to(torch.float32) * scales_expanded).to(out_dtype)


def w4a16_linear_ref(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
) -> torch.Tensor:
    """PyTorch reference for W4A16 weight-only linear layer supporting arbitrary leading dims."""
    orig_shape = x.shape
    k = orig_shape[-1]
    n = _validate_w4a16_inputs(k, qweight, scales, bias=bias, group_size=group_size)
    if x.numel() == 0 or n == 0:
        return x.new_empty((*orig_shape[:-1], n))
    x_2d = x.reshape(-1, k)
    w_kn = dequantize_w4a16_ref(qweight, scales, group_size=group_size, out_dtype=x.dtype)
    out = torch.matmul(x_2d, w_kn)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.reshape(*orig_shape[:-1], n)


def _select_split_k(
    m: int, n: int, k: int, block_m: int, block_n: int, block_k: int, group_size: int, num_sms: int
) -> int:
    """Fill at most one wave with splits, capped at four and 4 MiB of FP32 partials."""
    grid_mn = ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
    # Split on whole groups or whole tiles, whichever is larger. Keep at least
    # four tiles per split, even when the groups don't divide evenly.
    unit = max(block_k, group_size)
    units = (k + unit - 1) // unit
    min_units = max(1, 4 * block_k // unit)
    memory_limit = (4 * 1024 * 1024) // (4 * m * n)
    return max(1, min(4, num_sms // grid_mn, units // min_units, memory_limit))


if TRITON_AVAILABLE:

    def _select_gemm_config(m: int, n: int, k: int, group_size: int) -> tuple[int, int, int]:
        """Static tile selection keyed only on (m, group_size) for CUDA Graph safety."""
        del n, k
        # Keep the minimum portable MMA tile even for M=1. A dedicated
        # GEMV needs a separate benchmark against this masked Tensor Core path.
        block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
        block_n = 64
        block_k = min(64, max(16, group_size))
        return block_m, block_n, block_k

    @triton.jit
    def _w4a16_dequant_kernel(
        qweight_ptr,
        scales_ptr,
        out_ptr,
        N,
        K,
        sqw_k,
        sqw_n,
        ss_g,
        ss_n,
        so_k,
        so_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_K_PACK: tl.constexpr,
    ) -> None:
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)

        k_pack_total = K // 8
        k_pack_offs = pid_k * BLOCK_K_PACK + tl.arange(0, BLOCK_K_PACK)
        k_pack_mask = k_pack_offs < k_pack_total
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        qw_ptrs = qweight_ptr + k_pack_offs[:, None] * sqw_k + n_offs[None, :] * sqw_n
        packed = tl.load(qw_ptrs, mask=k_pack_mask[:, None] & n_mask[None, :], other=0)

        shifts = tl.arange(0, 8) * 4
        q_u4 = (packed[:, None, :] >> shifts[None, :, None]) & 0xF
        w_f32 = tl.reshape(
            ((q_u4 << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0,
            (BLOCK_K, BLOCK_N),
        )

        if BLOCK_K <= GROUP_SIZE:
            g_idx = (pid_k * BLOCK_K) // GROUP_SIZE
            s_vec = tl.load(
                scales_ptr + g_idx * ss_g + n_offs * ss_n,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            w_f32 = w_f32 * s_vec[None, :]
        else:
            g_offs = k_offs // GROUP_SIZE
            s_mat = tl.load(
                scales_ptr + g_offs[:, None] * ss_g + n_offs[None, :] * ss_n,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_f32 = w_f32 * s_mat

        out_ptrs = out_ptr + k_offs[:, None] * so_k + n_offs[None, :] * so_n
        tl.store(
            out_ptrs,
            w_f32.to(out_ptr.dtype.element_ty),
            mask=k_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_gemm_kernel(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        partial_ptr,
        M,
        N,
        K,
        sx_m,
        sx_k,
        sqw_k,
        sqw_n,
        ss_g,
        ss_n,
        sb_n,
        so_m,
        so_n,
        sp_sk,
        sp_m,
        sp_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_K_PACK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_BF16: tl.constexpr,
        IS_FP16: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        k_pack_total = K // 8
        # Both sizes are powers of two. A unit contains one full scale
        # group, or one masked tile for groups smaller than BLOCK_K.
        TILES_PER_UNIT: tl.constexpr = GROUP_SIZE // BLOCK_K if GROUP_SIZE >= BLOCK_K else 1
        num_units = tl.cdiv(K, BLOCK_K * TILES_PER_UNIT)
        start = pid_k * num_units // SPLIT_K
        end = (pid_k + 1) * num_units // SPLIT_K

        shifts = tl.arange(0, 8) * 4
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for unit in range(start, end):
            group_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for tile in tl.range(TILES_PER_UNIT, loop_unroll_factor=2):
                k_tile = unit * TILES_PER_UNIT + tile
                k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K
                k_pack_offs = k_tile * BLOCK_K_PACK + tl.arange(0, BLOCK_K_PACK)
                k_pack_mask = k_pack_offs < k_pack_total

                a_ptrs = x_ptr + m_offs[:, None] * sx_m + k_offs[None, :] * sx_k
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

                qw_ptrs = qweight_ptr + k_pack_offs[:, None] * sqw_k + n_offs[None, :] * sqw_n
                packed = tl.load(qw_ptrs, mask=k_pack_mask[:, None] & n_mask[None, :], other=0)

                q_u4 = (packed[:, None, :] >> shifts[None, :, None]) & 0xF

                if BLOCK_K <= GROUP_SIZE:
                    if IS_BF16:
                        v_f32 = ((q_u4 << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0
                        q_tile = tl.reshape(
                            (v_f32.to(tl.int32, bitcast=True) >> 16).to(tl.int16),
                            (BLOCK_K, BLOCK_N),
                        ).to(tl.bfloat16, bitcast=True)
                    elif IS_FP16:
                        q_u16 = (q_u4 | 0x6400).to(tl.int16)
                        q_tile = tl.reshape(q_u16, (BLOCK_K, BLOCK_N)).to(
                            tl.float16, bitcast=True
                        ) - tl.full((1, 1), 1032.0, dtype=tl.float16)
                    else:
                        q_f32 = ((q_u4 << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0
                        q_tile = tl.reshape(q_f32, (BLOCK_K, BLOCK_N)).to(a.dtype)
                    # IEEE prevents TF32 truncation for FP32 inputs. It has no
                    # effect on FP16/BF16 MMA.
                    group_acc = tl.dot(a, q_tile, group_acc, input_precision="ieee")
                else:
                    w_f32 = tl.reshape(
                        ((q_u4 << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0,
                        (BLOCK_K, BLOCK_N),
                    )
                    g_offs = k_offs // GROUP_SIZE
                    s_mat = tl.load(
                        scales_ptr + g_offs[:, None] * ss_g + n_offs[None, :] * ss_n,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    w_tile = tl.where(k_mask[:, None], w_f32 * s_mat, 0.0).to(a.dtype)
                    acc = tl.dot(a, w_tile, acc, out_dtype=tl.float32, input_precision="ieee")

            if BLOCK_K <= GROUP_SIZE:
                s_vec = tl.load(
                    scales_ptr + unit * ss_g + n_offs * ss_n, mask=n_mask, other=0.0
                ).to(tl.float32)
                acc += group_acc * s_vec[None, :]

        if SPLIT_K == 1:
            if HAS_BIAS:
                b_vec = tl.load(bias_ptr + n_offs * sb_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + b_vec[None, :]
            tl.store(
                out_ptr + m_offs[:, None] * so_m + n_offs[None, :] * so_n,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                partial_ptr + pid_k * sp_sk + m_offs[:, None] * sp_m + n_offs[None, :] * sp_n,
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )

    @triton.jit
    def _w4a16_splitk_reduce_kernel(
        partial_ptr,
        bias_ptr,
        out_ptr,
        N,
        sp_sk,
        sp_m,
        sp_n,
        sb_n,
        so_m,
        so_n,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ) -> None:
        m_idx = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(
                partial_ptr + s * sp_sk + m_idx * sp_m + n_offs * sp_n,
                mask=n_mask,
                other=0.0,
            )
        if HAS_BIAS:
            acc += tl.load(bias_ptr + n_offs * sb_n, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + m_idx * so_m + n_offs * so_n,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )


def dequantize_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.float32,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize packed (K//8, N) INT4 weights into (K, N) (Triton on CUDA, ref on CPU)."""
    if not (use_triton and TRITON_AVAILABLE and qweight.is_cuda):
        return dequantize_w4a16_ref(qweight, scales, group_size=group_size, out_dtype=out_dtype)

    if qweight.ndim != 2:
        raise ValueError(f"Expected 2D qweight (K//8, N), got shape {tuple(qweight.shape)}")
    k_pack, n = qweight.shape
    k = k_pack * 8
    _validate_w4a16_inputs(k, qweight, scales, bias=None, group_size=group_size)
    if k == 0 or n == 0:
        return torch.empty((k, n), dtype=out_dtype, device=qweight.device)

    if qweight.stride(-1) != 1:
        qweight = qweight.contiguous()
    if scales.stride(-1) != 1:
        scales = scales.contiguous()

    block_n = 64
    block_k = min(64, max(16, group_size))
    block_k_pack = block_k // 8
    out = torch.empty((k, n), dtype=out_dtype, device=qweight.device)
    grid = (triton.cdiv(k_pack, block_k_pack), triton.cdiv(n, block_n))
    _w4a16_dequant_kernel[grid](
        qweight,
        scales,
        out,
        n,
        k,
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_K_PACK=block_k_pack,
        num_warps=4,
    )
    return out


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
    use_triton: bool = True,
) -> torch.Tensor:
    """Execute W4A16 linear (Tensor Core Triton GEMM for M<128, dequant+cuBLAS for M>=128)."""
    if not (use_triton and TRITON_AVAILABLE and x.is_cuda):
        return w4a16_linear_ref(x, qweight, scales, bias=bias, group_size=group_size)

    orig_shape = x.shape
    k = orig_shape[-1]
    n = _validate_w4a16_inputs(k, qweight, scales, bias=bias, group_size=group_size)
    if x.numel() == 0 or n == 0:
        return x.new_empty((*orig_shape[:-1], n))

    x_2d = x.reshape(-1, k)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if qweight.stride(-1) != 1:
        qweight = qweight.contiguous()
    if scales.stride(-1) != 1:
        scales = scales.contiguous()

    m = int(x_2d.shape[0])
    if m >= 128:
        w_kn = dequantize_w4a16(
            qweight,
            scales,
            group_size=group_size,
            out_dtype=x_2d.dtype,
            use_triton=True,
        )
        if bias is not None:
            out = torch.addmm(bias.to(x_2d.dtype), x_2d, w_kn)
        else:
            out = torch.matmul(x_2d, w_kn)
        return out.reshape(*orig_shape[:-1], n)

    has_bias = bias is not None
    bias_buf = bias if bias is not None else x_2d
    out = torch.empty((m, n), dtype=x_2d.dtype, device=x_2d.device)

    block_m, block_n, block_k = _select_gemm_config(m, n, k, group_size)
    block_k_pack = block_k // 8
    num_sms = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
    split_k = _select_split_k(m, n, k, block_m, block_n, block_k, group_size, num_sms)
    partial = (
        torch.empty((split_k, m, n), dtype=torch.float32, device=x_2d.device)
        if split_k > 1
        else out
    )
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n), split_k)
    _w4a16_gemm_kernel[grid](
        x_2d,
        qweight,
        scales,
        bias_buf,
        out,
        partial,
        m,
        n,
        k,
        x_2d.stride(0),
        x_2d.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        bias_buf.stride(0) if has_bias else 1,
        out.stride(0),
        out.stride(1),
        partial.stride(0) if split_k > 1 else 0,
        partial.stride(1) if split_k > 1 else 0,
        partial.stride(2) if split_k > 1 else 0,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_K_PACK=block_k_pack,
        SPLIT_K=split_k,
        HAS_BIAS=has_bias,
        IS_BF16=(x_2d.dtype == torch.bfloat16),
        IS_FP16=(x_2d.dtype == torch.float16),
        num_warps=4,
        num_stages=3 if x_2d.dtype in (torch.bfloat16, torch.float16) else 2,
    )
    if split_k > 1:
        _w4a16_splitk_reduce_kernel[(m, triton.cdiv(n, 64))](
            partial,
            bias_buf,
            out,
            n,
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
            bias_buf.stride(0) if has_bias else 1,
            out.stride(0),
            out.stride(1),
            SPLIT_K=split_k,
            BLOCK_N=64,
            HAS_BIAS=has_bias,
        )

    return out.reshape(*orig_shape[:-1], n)


class W4A16Linear(nn.Module):
    """Weight-only symmetric INT4 linear module with group-wise scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> W4A16Linear:
        resolved_g = resolve_group_size(linear.in_features, group_size)
        qweight, scales = pack_w4a16_weight(linear.weight, group_size=resolved_g)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            qweight=qweight,
            scales=scales,
            bias=linear.bias,
            group_size=resolved_g,
        )

    def forward(self, x: torch.Tensor, use_triton: bool | None = None) -> torch.Tensor:
        use_tri = self.use_triton if use_triton is None else use_triton
        qweight: torch.Tensor = self.qweight  # type: ignore[assignment]
        scales: torch.Tensor = self.scales  # type: ignore[assignment]
        bias: torch.Tensor | None = self.bias  # type: ignore[assignment]
        return w4a16_linear(
            x,
            qweight,
            scales,
            bias=bias,
            group_size=self.group_size,
            use_triton=use_tri,
        )

    def weight_bytes(self) -> int:
        qweight: torch.Tensor = self.qweight  # type: ignore[assignment]
        scales: torch.Tensor = self.scales  # type: ignore[assignment]
        bias: torch.Tensor | None = self.bias  # type: ignore[assignment]
        total = qweight.numel() * qweight.element_size() + scales.numel() * scales.element_size()
        if bias is not None:
            total += bias.numel() * bias.element_size()
        return total
