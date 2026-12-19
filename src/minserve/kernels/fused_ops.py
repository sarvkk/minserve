from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """PyTorch reference for RMSNorm computing variance and rsqrt in float32."""
    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(input_dtype) * weight


def fused_add_rms_norm_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for pure (non-mutating) residual add + RMSNorm."""
    new_res = x + residual
    normed = rms_norm_ref(new_res, weight, eps)
    return normed, new_res


def fused_silu_mul_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """PyTorch reference for fused SwiGLU over packed (..., 2 * N) gate+up tensor."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


if TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        sx_m,
        so_m,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        x = tl.load(x_ptr + row * sx_m + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out_ty = out_ptr.dtype.element_ty
        out = (x * inv_rms).to(out_ty).to(tl.float32) * w
        tl.store(out_ptr + row * so_m + offs, out.to(out_ty), mask=mask)

    @triton.jit
    def _fused_add_rms_norm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        norm_out_ptr,
        res_out_ptr,
        sx_m,
        sr_m,
        sn_m,
        sro_m,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        out_ty = res_out_ptr.dtype.element_ty
        x = tl.load(x_ptr + row * sx_m + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * sr_m + offs, mask=mask, other=0.0).to(tl.float32)
        res_cast = (x + r).to(out_ty)
        tl.store(res_out_ptr + row * sro_m + offs, res_cast, mask=mask)

        r_f32 = res_cast.to(tl.float32)
        var = tl.sum(r_f32 * r_f32, axis=0) / N
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        norm_ty = norm_out_ptr.dtype.element_ty
        normed = (r_f32 * inv_rms).to(norm_ty).to(tl.float32) * w
        tl.store(norm_out_ptr + row * sn_m + offs, normed.to(norm_ty), mask=mask)

    @triton.jit
    def _fused_silu_mul_kernel(
        gu_ptr,
        out_ptr,
        sgu_m,
        so_m,
        N,
        BLOCK_N: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N

        base = gu_ptr + row * sgu_m
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + N + offs, mask=mask, other=0.0).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        tl.store(out_ptr + row * so_m + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply RMSNorm over the last dimension of an arbitrary-rank tensor."""
    if not (use_triton and TRITON_AVAILABLE and x.is_cuda):
        return rms_norm_ref(x, weight, eps)

    dim = x.shape[-1]
    x_2d = x.reshape(-1, dim)
    num_rows = x_2d.shape[0]
    if num_rows == 0:
        return torch.empty_like(x)

    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if weight.stride(0) != 1:
        weight = weight.contiguous()

    out = torch.empty(x_2d.shape, dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(dim)
    num_warps = 4 if block_n <= 1024 else 8
    _rms_norm_kernel[(num_rows,)](
        x_2d,
        weight,
        out,
        x_2d.stride(0),
        out.stride(0),
        dim,
        eps,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return out.view(x.shape)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused non-mutating residual addition and RMSNorm returning (normed, new_residual)."""
    if not (use_triton and TRITON_AVAILABLE and x.is_cuda):
        return fused_add_rms_norm_ref(x, residual, weight, eps)

    if x.shape != residual.shape:
        raise ValueError(f"Shape mismatch: x={tuple(x.shape)}, residual={tuple(residual.shape)}")

    dim = x.shape[-1]
    x_2d = x.reshape(-1, dim)
    r_2d = residual.reshape(-1, dim)
    num_rows = x_2d.shape[0]
    if num_rows == 0:
        return torch.empty_like(x), torch.empty_like(residual)

    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if r_2d.stride(-1) != 1:
        r_2d = r_2d.contiguous()
    if weight.stride(0) != 1:
        weight = weight.contiguous()

    norm_out = torch.empty(x_2d.shape, dtype=x.dtype, device=x.device)
    res_out = torch.empty(x_2d.shape, dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(dim)
    num_warps = 4 if block_n <= 1024 else 8
    _fused_add_rms_norm_kernel[(num_rows,)](
        x_2d,
        r_2d,
        weight,
        norm_out,
        res_out,
        x_2d.stride(0),
        r_2d.stride(0),
        norm_out.stride(0),
        res_out.stride(0),
        dim,
        eps,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return norm_out.view(x.shape), res_out.view(x.shape)


def fused_silu_mul(gate_up: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Fused SiLU(gate) * up over a packed (..., 2 * N) projection output."""
    if not (use_triton and TRITON_AVAILABLE and gate_up.is_cuda):
        return fused_silu_mul_ref(gate_up)

    last_dim = gate_up.shape[-1]
    if last_dim % 2 != 0:
        raise ValueError(f"Expected even last dimension for gate_up, got {last_dim}")
    n = last_dim // 2
    out_shape = (*gate_up.shape[:-1], n)
    gu_2d = gate_up.reshape(-1, last_dim)
    num_rows = gu_2d.shape[0]
    if num_rows == 0 or n == 0:
        return gate_up.new_empty(out_shape)

    if gu_2d.stride(-1) != 1:
        gu_2d = gu_2d.contiguous()

    out = torch.empty((num_rows, n), dtype=gate_up.dtype, device=gate_up.device)
    block_n = 1024
    grid = (num_rows, triton.cdiv(n, block_n))
    _fused_silu_mul_kernel[grid](
        gu_2d,
        out,
        gu_2d.stride(0),
        out.stride(0),
        n,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out.view(out_shape)
