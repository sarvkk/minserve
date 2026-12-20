# minserve

`minserve` is a minimal LLM serving engine built from scratch in Python and Triton for Qwen2, Qwen2.5, and Qwen3 checkpoints. It runs full unit and parity tests on CPU and benchmarks real model weights on NVIDIA L4 and A100-80GB GPUs.

For procedures to run tests, the HTTP server, and Colab benchmarks, read [the how-to guide](docs/how-to-run.md). For architecture trade-offs, roofline math, and bugs found on L4 and A100-80GB, read [the design notes](docs/design-notes.md).

## Quick start

```bash
uv sync --extra cpu --extra dev --extra server
uv run pytest -v
uv run python -m benchmarks.roofline_report --model qwen2.5-3b --gpu L4
```

## Benchmark summary

All GPU benchmarks below ran `Qwen/Qwen2.5-3B-Instruct` in `bfloat16`. Milestones M1 through M5 ran on one Google Colab NVIDIA L4 (`24 GB` VRAM, `300 GB/s` HBM bandwidth, `121 TFLOP/s` dense FP16, `403.3 FLOPs/byte` ridge point). The `vLLM` comparison ran on both the L4 and one NVIDIA A100-80GB (`NVIDIA A100-SXM4-80GB`, `80 GB` VRAM, `2039 GB/s` HBM2e, `312 TFLOP/s` dense FP16, `153.0 FLOPs/byte` ridge point).

### Single-request decode progression

At batch size `1`, the analytical L4 HBM bandwidth ceiling is `48.6 tok/s` (`20.58 ms` per token) across `results/m1_l4_baseline.json` and `results/m4_l4_cudagraph.json`. Regenerate the baselines with `python -m benchmarks.bench_m1_baseline` and `python -m benchmarks.bench_m4_cudagraph_vllm`, and the speculative numbers with `python -m benchmarks.bench_m5_speculative`.

| Engine configuration | Decode (`tok/s`) | TPOT (`ms`) | HBM ceiling (%) | Artifact |
| :--- | ---: | ---: | ---: | :--- |
| HuggingFace `transformers.generate` | 25.5 | 39.18 | 52.5% | [m1_l4_baseline.json](results/m1_l4_baseline.json) |
| `MinimalEngine` eager | 28.7 | 34.89 | 59.0% | [m1_l4_baseline.json](results/m1_l4_baseline.json) |
| `PagedEngine` with Triton (`B=1`) | 28.0 | 35.68 | 57.7% | [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) |
| `PagedEngine` with Triton and CUDA Graphs (`B=1`) | 37.3 | 26.79 | 76.9% | [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) |
| `SpeculativeEngine` (`Qwen2.5-0.5B-Instruct`, `K=6`, mean) | 47.4 | 21.10 | 97.5% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (`Qwen2.5-0.5B-Instruct`, `K=6`, RAG) | 56.8 | 17.62 | 116.9% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (N-gram `n=3`, `K=5`, mean) | 43.9 | 22.80 | 90.4% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (N-gram `n=3`, `K=5`, RAG) | 57.0 | 17.56 | 117.3% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |

On coding and RAG, speculative decoding reads the 3B model weights once for multiple accepted tokens, so output rate exceeds the single-token B=1 HBM ceiling. On open-ended chat (`28.7%` acceptance at `K=6`), neural drafting drops to `32.3 tok/s`, which is slower than the `36.8 tok/s` `B=1` CUDA Graph baseline.

### Pure-decode CUDA Graph batch sweep

Measurements used `64`-token prompts and `64` decode steps at fixed batch size with `ignore_eos=True` ([m4_l4_cudagraph.json](results/m4_l4_cudagraph.json)).

| Batch size | Eager (`tok/s`) | CUDA Graph (`tok/s`) | Speedup | Graph TPOT (`ms`) | L4 roofline (`tok/s`) | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.0 | 37.3 | 1.33x | 26.79 | 48.6 | 76.9% |
| 2 | 56.6 | 71.2 | 1.26x | 28.08 | 97.1 | 73.3% |
| 4 | 111.0 | 144.1 | 1.30x | 27.77 | 194.0 | 74.3% |
| 8 | 223.5 | 283.6 | 1.27x | 28.21 | 387.1 | 73.3% |
| 16 | 441.2 | 547.9 | 1.24x | 29.20 | 770.7 | 71.1% |

### Comparison against vLLM

[bench_vllm_comparison.py](benchmarks/bench_vllm_comparison.py) compares `minserve` and `vLLM 0.35.0` in separate processes on the same GPU. Both engines receive identical deterministic token-ID prompts: `64` input tokens, `128` output tokens, `temperature=0.0`, `ignore_eos=True`, and prefix caching disabled.

On NVIDIA L4 ([l4_vllm_comparison.json](results/l4_vllm_comparison.json)):

| Batch size | `minserve` eager (`tok/s`) | `minserve` graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | `minserve` HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.3 | 36.9 | 39.1 | 94.5% | 76.5% |
| 4 | 113.1 | 141.3 | 151.0 | 93.6% | 74.0% |
| 8 | 220.7 | 274.7 | 296.7 | 92.6% | 72.7% |
| 16 | 421.8 | 515.3 | 572.4 | 90.0% | 70.4% |
| 32 | 781.1 | 876.8 | 1019.2 | 86.0% | 63.0% |

The shared-prefix burst runs `32` requests with prefix caching enabled on both engines. Each request shares a warm `256`-token prefix, appends `24` to `48` fresh suffix tokens, and generates `64` output tokens.

On L4, `minserve` reached `677.3 tok/s` eager (`3.024 s`, `88.2%` prefix hit rate) and `730.8 tok/s` with CUDA Graphs (`2.802 s`, `88.2%` hit rate, `63` replays). `vLLM 0.35.0` reached `1000.6 tok/s` (`2.047 s`), so `minserve` achieved `73.0%` of `vLLM`.

On NVIDIA L4 after M6 operator fusion, Split-K decode, batched Triton prefill, and batched sampling ([l4_m6_minserve.json](results/l4_m6_minserve.json), compared against the same `vLLM 0.35.0` reference):

| Batch size | `minserve` M6 eager (`tok/s`) | `minserve` M6 graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | `minserve` HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.7 | 39.4 | 39.1 | 100.8% | 81.2% |
| 4 | 139.4 | 152.9 | 151.0 | 101.3% | 79.1% |
| 8 | 273.2 | 299.7 | 296.7 | 101.0% | 78.4% |
| 16 | 535.3 | 576.5 | 572.4 | 100.7% | 77.3% |
| 32 | 1006.6 | 1034.2 | 1019.2 | 101.5% | 72.0% |

On the L4 shared-prefix burst, M6 reached `768.4 tok/s` eager (`2.665 s`, `88.2%` hit rate) and `992.8 tok/s` with CUDA Graphs (`2.063 s`, `87.9%` hit rate, `63` replays), which is `99.2%` of `vLLM 0.35.0` (`1000.6 tok/s`).

On NVIDIA A100-80GB ([a100_vllm_comparison.json](results/a100_vllm_comparison.json)):

| Batch size | `minserve` eager (`tok/s`) | `minserve` graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | `minserve` HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.5 | 119.7 | 166.4 | 71.9% | 37.4% |
| 4 | 116.3 | 469.7 | 665.3 | 70.6% | 37.5% |
| 8 | 223.4 | 874.6 | 1313.2 | 66.6% | 35.8% |
| 16 | 439.7 | 1521.2 | 2487.7 | 61.1% | 32.6% |
| 32 | 833.2 | 2512.3 | 4614.1 | 54.4% | 29.4% |
| 64 | 1503.3 | 3675.1 | 7945.4 | 46.3% | 24.3% |

On A100-80GB, `minserve` reached `706.2 tok/s` eager (`2.900 s`, `87.9%` prefix hit rate) and `1609.9 tok/s` with CUDA Graphs (`1.272 s`, `88.2%` hit rate, `63` replays). `vLLM 0.35.0` reached `4224.8 tok/s` (`0.485 s`), so `minserve` achieved `38.1%` of `vLLM`.

On NVIDIA A100-80GB after M6 operator fusion, Split-K decode, batched Triton prefill, and batched sampling ([a100_m6_minserve.json](results/a100_m6_minserve.json), compared against the `vLLM 0.35.0` reference in [a100_vllm_comparison.json](results/a100_vllm_comparison.json) on the same deterministic workload, `seed=2026`):

| Batch size | `minserve` M6 eager (`tok/s`) | `minserve` M6 graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | `minserve` HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39.1 | 171.5 | 166.4 | 103.0% | 53.3% |
| 4 | 150.9 | 725.0 | 665.3 | 109.0% | 56.6% |
| 8 | 297.6 | 1410.3 | 1313.2 | 107.4% | 55.2% |
| 16 | 605.2 | 2651.0 | 2487.7 | 106.6% | 52.5% |
| 32 | 1346.7 | 4826.6 | 4614.1 | 104.6% | 49.7% |
| 64 | 2482.2 | 8289.3 | 7945.4 | 104.3% | 45.8% |

On the A100-80GB shared-prefix burst, M6 reached `966.0 tok/s` eager (`2.120 s`, `88.2%` hit rate) and `3903.8 tok/s` with CUDA Graphs (`0.525 s`, `87.9%` hit rate, `63` replays). That is `92.4%` of `vLLM 0.35.0` (`4224.8 tok/s`) and `2.42x` over v0.1.0.

### Shared-prefix serving

The workload sent `16` Poisson requests at `10.0 req/s` sharing a `256`-token prefix with `24` to `48` suffix tokens and `48` output tokens.

In [m3_l4_paged.json](results/m3_l4_paged.json) (`max_num_seqs=8`, `chunk_budget=128`, `num_blocks=256`):

| Policy | Output (`tok/s`) | TTFT p50 (`ms`) | TTFT p99 (`ms`) | TPOT p50 (`ms`) | Prefix hit (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `M2 Slot + Chunked` | 97.9 | 746.9 | 4061.9 | 70.1 | 0.0% |
| `M3 Paged + Triton` | 158.6 | 638.1 | 2456.2 | 41.6 | 0.0% |
| `M3 Paged + Radix` | 196.5 | 163.0 | 1503.0 | 36.0 | 83.1% |

In [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) (`max_num_seqs=16`, `chunk_budget=256`, `num_blocks=512`):

| Policy | Output (`tok/s`) | TTFT p50 (`ms`) | TPOT p50 (`ms`) | Prefix hit (%) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `M3 Paged + Radix` (eager) | 295.3 | 96.0 | 38.5 | 83.1% | 62 scheduler steps |
| `M4 Paged + Radix + CUDA Graph` | 334.4 | 88.1 | 33.1 | 83.1% | 53 graph replays |
| `M4 HTTP SSE` (async client) | 317.8 | n/a | n/a | 96.9% | `1611.9 ms` end-to-end p50 |

### Triton kernel parity and microbenchmark

Across `42` test cases covering `fused_rope_and_kv_write` (`T = 1, 16, 128`) and `paged_decode_attention` (`Qwen2.5-3B` and `Qwen3-4B` GQA shapes, `B = 1, 8, 32`, context `64` to `2048`), Triton matched the PyTorch references with `max_diff` `2.26e-6` in `float32` and `3.91e-3` in `bfloat16` ([m3_l4_paged.json](results/m3_l4_paged.json)). At `B=16` and `ctx=1024` in `bfloat16`, `paged_decode_attention` finished in `0.169 ms` compared with `3.318 ms` for the PyTorch gather and SDPA reference (`19.65x` speedup).

The M6 suite in [bench_m6_fusion.py](benchmarks/bench_m6_fusion.py) adds `rms_norm`, `fused_add_rms_norm`, `fused_silu_mul`, GQA head-grouped Split-K `paged_decode_attention`, and batched `paged_prefill_attention` ([l4_m6_kernels.json](results/l4_m6_kernels.json)). All `126` CUDA checks passed with `max_diff` `3.22e-6` in `float32` and `0.0625` in `bfloat16` (1 ULP in `bfloat16` for `|y|` in `[8, 16)` on `fused_silu_mul`). On L4 in `bfloat16`, `paged_decode_attention` ran in `0.154 ms` at `B=1`, `ctx=2048` (`1.92x`) and `0.149 ms` at `B=16`, `ctx=1024` (`23.40x`). Batched `paged_prefill_attention` ran in `0.150 ms` at `B=64`, `q_len=64` (`95.58x`) and `0.246 ms` on `Prefix32` (`51.58x`). On A100-80GB ([a100_m6_kernels.json](results/a100_m6_kernels.json)), all `126` CUDA checks passed (`3.22e-6` `float32`, `0.0625` `bfloat16`). Decode attention ran in `0.158 ms` at `B=1`, `ctx=2048` (`1.84x`) and `0.149 ms` at `B=16`, `ctx=1024` (`23.14x`). Prefill attention ran in `0.143 ms` at `B=64`, `q_len=64` (`103.37x`) and `0.227 ms` on `Prefix32` (`56.09x`).

### Weight and KV cache quantization (M7)

`minserve` implements symmetric group-wise `W4A16` (INT4 weight-only) linear kernels in [w4a16_ops.py](src/minserve/kernels/w4a16_ops.py) and dynamic per-token-per-head `fp8` (`float8_e4m3fn`, `sm >= 8.9`) and `int8` (all GPUs including A100 `sm_80`) paged KV caches in [paged_ops.py](src/minserve/kernels/paged_ops.py) and [kv_cache.py](src/minserve/kv_cache.py). Regenerate with `python -m benchmarks.bench_m7_quant --device cuda --run-model`.

On NVIDIA L4 (`sm_89`, `Qwen/Qwen2.5-3B-Instruct`, `group_size=128`, [l4_m7_quant.json](results/l4_m7_quant.json)), embeddings, `lm_head`, norms, and attention biases remain `bfloat16`:

- Resident weights dropped from `6.17 GB` to `2.05 GB` (`3.01x` reduction, `66.7%` saved).
- The KV pool dropped from `0.70 GB` to `0.36 GB` (`1.94x` capacity, `48.4%` saved including `float32` scales).
- All `180` CUDA Triton parity checks passed (`max_diff` `8.34e-6` in `float32`, `0.03125` in `bfloat16`, `max_kv_ulp_diff=1` for both `int8` and native `fp8`, covering `dequantize_w4a16`, `M=0` to `256`, `group_size=8`, and native `float16` `0x6400` unpack).
- In `128 MiB` L2-flushed CUDA-Graph microbenchmarks, `W4A16` beat `bfloat16` `F.linear` by `2.41x` to `3.09x` at `M=1` (`o_proj` `0.020` vs `0.053 ms`, `qkv_proj` `0.028` vs `0.067 ms`, `down_proj` `0.077` vs `0.238 ms`, `gate_up_proj` `0.135` vs `0.418 ms`), `2.48x` to `3.70x` at `M=4`, `2.48x` to `3.52x` at `M=16`, and `2.04x` to `3.83x` at `M=64`, while `M=512` (`dequantize_w4a16` plus cuBLAS) ran at `0.62x` to `0.87x`. At `ctx=2048`, `paged_decode_attention` improved from `0.026 ms` to `0.020 ms` (`1.25x` `int8` and `fp8`) at `B=1`, and from `0.187 ms` to `0.134 ms` (`1.40x` `int8` and `fp8`) at `B=16`.

End-to-end L4 throughput (`prompt=64`, `decode=128`, CUDA Graphs, `long_b16_p1024` with `B=16` and `prompt=1024`, using bit-exact zero-`I2F`/zero-`F2F` `bfloat16` bit-shift unpack, `4 MiB` L2-bounded Split-K, and `dequantize_w4a16` plus cuBLAS for `M >= 128`):

| Case | `bf16` (`tok/s`) | `w4a16 + bf16kv` (`tok/s`) | `w4a16 + int8kv` (`tok/s`) | `w4a16 + fp8kv` (`tok/s`) | Best gain vs `bf16` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 39.5 | 97.5 (`9.97 ms`) | 97.4 | 97.0 | 2.47x |
| `B=4` | 153.9 | 370.7 (`10.29 ms`) | 373.7 | 372.5 | 2.43x |
| `B=8` | 303.1 | 707.5 (`10.63 ms`) | 713.3 | 713.7 | 2.35x |
| `B=16` | 583.2 | 1287.7 (`11.31 ms`) | 1297.6 | 1292.4 | 2.23x |
| `B=32` | 1047.9 | 2149.3 (`12.87 ms`) | 2180.1 | 2184.4 | 2.08x |
| `long_b16_p1024` | 364.3 | 520.7 | 530.7 | 528.4 | 1.46x |

At `B=1`, `w4a16` runs at `97.5 tok/s` e2e (`100.3 tok/s` pure decode, `2.06x` past L4's `48.6 tok/s` `bfloat16` HBM ceiling). From `B=4` through `B=32` (`2184.4` vs `2149.3 tok/s` with `fp8` KV) and on `long_b16_p1024` (`530.7` vs `520.7 tok/s`, `1195.7 tok/s` pure decode with `int8` KV), 8-bit KV now beats `bfloat16` KV end-to-end. ChatML-formatted prompts produced coherent answers across all four modes, though AWQ or GPTQ remains necessary for general 4-bit fidelity, and `fp8` KV requires Ada or Hopper (`sm >= 8.9`, so Ampere and A100 GPUs use `int8`).

On NVIDIA A100-80GB (`sm_80`, `2039 GB/s` HBM2e, [a100_m7_quant.json](results/a100_m7_quant.json), v3 kernel), all `144` CUDA Triton parity checks passed (`max_diff` `3.81e-6` in `float32`, `0.03125` in `bfloat16`, bit-exact `int8` KV with `max_kv_ulp_diff=0`, `fp8_guard_verified=True`, including native `float16` `0x6400`). Resident weights dropped from `6.17 GB` to `2.05 GB` (`3.01x`), and the KV pool dropped from `0.70 GB` to `0.36 GB` (`48.4%` saved):

| Case | `bf16` (`tok/s`) | `w4a16 + bf16kv` (`tok/s`) | `w4a16 + int8kv` (`tok/s`) | Best gain vs `bf16` |
| :--- | ---: | ---: | ---: | ---: |
| `B=1` | 169.9 | 200.9 (`4.67 ms`) | 199.3 (`4.71 ms`) | 1.18x |
| `B=4` | 718.6 | 775.7 (`4.80 ms`) | 771.2 (`4.85 ms`) | 1.08x |
| `B=8` | 1403.2 | 1509.6 (`4.94 ms`) | 1495.4 (`5.00 ms`) | 1.08x |
| `B=16` | 2635.2 | 2807.5 (`5.31 ms`) | 2786.7 (`5.37 ms`) | 1.07x |
| `B=32` | 4634.3 | 4590.8 (`6.37 ms`) | 4565.5 (`6.40 ms`) | 0.99x |
| `long_b16_p1024` | 1358.6 | 1361.4 | 1292.8 | 1.00x |

`4 MiB` L2-bounded Split-K flipped narrow projections past `bfloat16` (`qkv_proj` `0.017` vs `0.022 ms`, `1.24x` at `M=1` and `1.44x` at `M=16`, `o_proj` `0.017` vs `0.018 ms`, `1.06x`), lifting A100-80GB `B=1` to `200.9 tok/s` e2e (`214.1 tok/s` pure decode, `4.67 ms` TPOT, `1.18x` vs `bfloat16`, `120.7%` of `vLLM 0.35.0` at `166.4 tok/s`). `W4A16` beat `bfloat16` across `B=1` through `B=16` (`1.07x` to `1.18x`), matched on `long_b16_p1024` (`2266.9` vs `2143.0 tok/s` pure decode), and lifted `M=64` microbenchmarks (`gate_up_proj` `1.02x`, `qkv_proj` `0.84x`, `o_proj` `0.79x`, `down_proj` `0.82x`). Even with zero `I2F` and zero inner-loop `F2F` in PTX, `gate_up_proj` at `M=1` stayed flat at `0.054` vs `0.079 ms` (`1.45x`, `415 GB/s` raw INT4) and `down_proj` at `0.042` vs `0.061 ms` (`1.46x`), showing the remaining Triton ceiling on `2039 GB/s` HBM2e is Triton's `st.shared::cta.b16` plus `ldmatrix` layout round-trip rather than conversion instructions, while `int8` KV decode (`0.124` vs `0.101 ms` at `B=16`, `ctx=2048`) buys `48.4%` capacity rather than latency on A100.

## Repository layout

Source files in `src/minserve/` total `7,119` lines across `17` Python files (`wc -l src/minserve/*.py src/minserve/kernels/*.py`). The suite in `tests/` contains `96` CPU unit, parity, and statistical tests across `9` files (`uv run pytest -v`).

| Path | Role and key symbols |
| :--- | :--- |
| [src/minserve/config.py](src/minserve/config.py) | `ModelConfig`, `PRESET_CONFIGS` for Qwen2, Qwen2.5, and Qwen3 |
| [src/minserve/model.py](src/minserve/model.py) | `QwenForCausalLM`, packed `qkv_proj` and `gate_up_proj`, `quantize_w4a16`, static RoPE cache, `safetensors` loader |
| [src/minserve/kv_cache.py](src/minserve/kv_cache.py) | `ContiguousKVCache`, `SlotKVCache`, `PagedKVCache` (`auto`, `fp8`, `int8`), `resolve_kv_cache_dtype` |
| [src/minserve/block_manager.py](src/minserve/block_manager.py) | `BlockManager`, `RadixNode` with LRU leaf eviction and prefix dedup |
| [src/minserve/sequence.py](src/minserve/sequence.py) | `Sequence`, `SequenceStatus`, TTFT and TPOT metrics |
| [src/minserve/scheduler.py](src/minserve/scheduler.py) | `Scheduler`, `PagedScheduler` with chunked prefill, LIFO preemption, and `kv_cache_dtype` |
| [src/minserve/kernels/fused_ops.py](src/minserve/kernels/fused_ops.py) | `rms_norm`, `fused_add_rms_norm`, `fused_silu_mul` in Triton and PyTorch |
| [src/minserve/kernels/paged_ops.py](src/minserve/kernels/paged_ops.py) | `fused_rope_and_kv_write`, Split-K `paged_decode_attention`, `paged_prefill_attention` (`fp8`/`int8` KV), `check_fp8_triton_support` |
| [src/minserve/kernels/w4a16_ops.py](src/minserve/kernels/w4a16_ops.py) | `pack_w4a16_weight`, `dequantize_w4a16`, `w4a16_linear`, `W4A16Linear` with Tensor Core Triton GEMM, cuBLAS prefill fallback, and PyTorch refs |
| [src/minserve/cudagraph.py](src/minserve/cudagraph.py) | `CUDAGraphRunner` with bucket padding, pinned host staging, `replay_from_lists`, and `slot_mapping = -1` guard |
| [src/minserve/engine.py](src/minserve/engine.py) | `MinimalEngine`, `ContinuousEngine`, `PagedEngine` |
| [src/minserve/sampler.py](src/minserve/sampler.py) | `SamplingParams`, `logits_to_probs`, `sample_next_token`, `sample_batch` |
| [src/minserve/server.py](src/minserve/server.py) | `AsyncPagedEngine`, `create_app`, OpenAI `/v1/completions` and `/v1/chat/completions` SSE server with quantization CLI flags |
| [src/minserve/speculative.py](src/minserve/speculative.py) | `SpeculativeEngine`, `NeuralDraftProposer`, `NgramDraftProposer`, `verify_draft_tokens` |
| [src/minserve/roofline.py](src/minserve/roofline.py) | `HARDWARE_SPECS`, `w4a16_weight_bytes`, `decode_step_analysis`, `prefill_analysis`, `crossover_batch_size` |
| [benchmarks/](benchmarks/) | `roofline_report.py`, `bench_m1_baseline.py` through `bench_m7_quant.py`, and `bench_vllm_comparison.py` |
| [tests/](tests/) | `96` tests across parity, KV cache, continuous batching, paged Radix, CUDA Graphs, HTTP SSE, speculative TVD, fused ops, and quantization |

## Supported models and scope

`minserve` loads single-file and sharded HuggingFace `safetensors` checkpoints for `Qwen2`, `Qwen2.5`, and `Qwen3` architectures, supporting GQA, optional QK-Norm, tied or untied embeddings, symmetric RTN `W4A16` body weights, and dynamic `fp8` (`sm >= 8.9`) or `int8` (all CUDA GPUs) paged KV caches on CPU (`float32`) or one CUDA GPU (`float32`, `float16`, `bfloat16`). Multi-GPU tensor parallelism, `FP8` weights, AWQ or GPTQ activation-aware calibration, and piecewise CUDA Graphs for mixed prefill steps are not implemented.
