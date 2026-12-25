# minserve

Minimal LLM serving engine built from scratch in Python and Triton for **Qwen2**, **Qwen2.5**, and **Qwen3** checkpoints (`7,119` LOC, `11` Triton kernels, `96` CPU tests). Runs full unit and parity tests on CPU and benchmarks real weights on NVIDIA L4 and A100-80GB GPUs.

[How-to Guide](docs/how-to-run.md) · [Design Notes & Roofline Math](docs/design-notes.md) · [Benchmarks](#benchmarks) · [Repository Layout](#repository-layout)

---

## Highlights

Measured on `Qwen/Qwen2.5-3B-Instruct` against `vLLM 0.35.0` (`64` prompt, `128` decode, `temperature=0.0`, `ignore_eos=True`).

| Benchmark | GPU | Result | vs Reference | Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **BF16 Decode (`B=1`–`64`)** | A100-80GB | `171.5` – `8,289.3 tok/s` | **103.0% – 109.0%** of `vLLM` | [a100_m6_minserve.json](results/a100_m6_minserve.json) |
| **BF16 Decode (`B=1`–`32`)** | L4 | `39.4` – `1,034.2 tok/s` | **100.7% – 101.5%** of `vLLM` | [l4_m6_minserve.json](results/l4_m6_minserve.json) |
| **W4A16 + BF16 KV (`B=1`)** | A100-80GB | `200.9 tok/s` (`4.67 ms` TPOT) | **1.18x** vs BF16 (`120.7%` of `vLLM`) | [a100_m7_quant.json](results/a100_m7_quant.json) |
| **W4A16 + BF16 KV (`B=1`), FP8 KV (`B=32`)** | L4 | `97.5` – `2,184.4 tok/s` | **2.08x – 2.47x** vs BF16 | [l4_m7_quant.json](results/l4_m7_quant.json) |
| **Speculative Decode (RAG)** | L4 | `57.0 tok/s` (N-gram) / `56.8` (0.5B) | **117%** of L4 BF16 HBM ceiling | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| **Memory Footprint (M7)** | L4 / A100 | `2.05 GB` weights · `0.36 GB` KV | **3.01x** smaller weights · **1.94x** KV capacity | [l4_m7_quant.json](results/l4_m7_quant.json) |

---

## Architecture

```mermaid
flowchart LR
    API["HTTP SSE / Python API"] --> Sched["PagedScheduler · Radix Cache"]
    Sched --> Graph["CUDAGraphRunner"]
    Graph --> Model["QwenForCausalLM · W4A16"]
    Model --> Kernels["Triton · Fused Ops & Split-K PagedAttention"]
```

- **Continuous batching & prefix reuse:** chunked prefill, LIFO preemption, and Radix-tree block deduplication with LRU leaf eviction.
- **Custom Triton kernels:** `rms_norm`, `fused_add_rms_norm`, `fused_silu_mul`, `fused_rope_and_kv_write`, head-grouped Split-K `paged_decode_attention`, batched `paged_prefill_attention`, and bit-exact `W4A16` INT4 GEMM.
- **Low-overhead execution:** bucketed CUDA Graphs with pinned host staging and batched GPU sampling.
- **Quantization & speculation:** symmetric group-wise `W4A16` weights, dynamic per-token-per-head `fp8` (`sm >= 8.9`) / `int8` (all CUDA GPUs) paged KV cache, plus neural and N-gram speculative decoding.

---

## Quick start

```bash
uv sync --extra cpu --extra dev --extra server
uv run pytest -v
uv run python -m benchmarks.roofline_report --model qwen2.5-3b --gpu L4
```

See [docs/how-to-run.md](docs/how-to-run.md) for the OpenAI-compatible HTTP server (`minserve-serve`) and Colab GPU benchmark commands.

---

## Benchmarks

All GPU runs use `Qwen/Qwen2.5-3B-Instruct` on either one Google Colab NVIDIA L4 (`24 GB`, `300 GB/s`, `121 TFLOP/s` FP16, `403.3 FLOPs/byte` ridge) or one NVIDIA A100-SXM4-80GB (`80 GB`, `2,039 GB/s`, `312 TFLOP/s` FP16, `153.0 FLOPs/byte` ridge).

### BF16 vs `vLLM 0.35.0` (M6)

[bench_vllm_comparison.py](benchmarks/bench_vllm_comparison.py) runs both engines in separate processes on identical deterministic token-ID prompts (`64` in, `128` out, `temperature=0.0`, `ignore_eos=True`, prefix caching disabled, `seed=2026`).

**NVIDIA A100-80GB** ([a100_m6_minserve.json](results/a100_m6_minserve.json) vs [a100_vllm_comparison.json](results/a100_vllm_comparison.json)):

| Batch | `minserve` eager (`tok/s`) | `minserve` graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39.1 | **171.5** | 166.4 | **103.0%** | 53.3% |
| 4 | 150.9 | **725.0** | 665.3 | **109.0%** | 56.6% |
| 8 | 297.6 | **1,410.3** | 1,313.2 | **107.4%** | 55.2% |
| 16 | 605.2 | **2,651.0** | 2,487.7 | **106.6%** | 52.5% |
| 32 | 1,346.7 | **4,826.6** | 4,614.1 | **104.6%** | 49.7% |
| 64 | 2,482.2 | **8,289.3** | 7,945.4 | **104.3%** | 45.8% |

> Shared-prefix burst (`32` requests, warm `256`-token prefix + `24`–`48` suffix, `64` output): `3,903.8 tok/s` (`0.525 s`, `87.9%` hit rate) vs `vLLM`'s `4,224.8 tok/s` (**92.4%**, `2.42x` over v0.1.0).

**NVIDIA L4** ([l4_m6_minserve.json](results/l4_m6_minserve.json) vs [l4_vllm_comparison.json](results/l4_vllm_comparison.json)):

| Batch | `minserve` eager (`tok/s`) | `minserve` graph (`tok/s`) | `vLLM 0.35.0` (`tok/s`) | Share of `vLLM` | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.7 | **39.4** | 39.1 | **100.8%** | 81.2% |
| 4 | 139.4 | **152.9** | 151.0 | **101.3%** | 79.1% |
| 8 | 273.2 | **299.7** | 296.7 | **101.0%** | 78.4% |
| 16 | 535.3 | **576.5** | 572.4 | **100.7%** | 77.3% |
| 32 | 1,006.6 | **1,034.2** | 1,019.2 | **101.5%** | 72.0% |

> Shared-prefix burst: `992.8 tok/s` (`2.063 s`, `87.9%` hit rate) vs `vLLM`'s `1,000.6 tok/s` (**99.2%**).

---

### Weight & KV Cache Quantization (M7)

Symmetric group-wise `W4A16` (`group_size=128`) in [w4a16_ops.py](src/minserve/kernels/w4a16_ops.py) with bit-exact zero-`I2F`/zero-`F2F` `bfloat16` bit-shift unpack, `4 MiB` L2-bounded Split-K, and `dequantize_w4a16` + cuBLAS prefill for `M >= 128`. Dynamic per-token-per-head `fp8` (`float8_e4m3fn`, `sm >= 8.9`) and `int8` (all GPUs) paged KV cache in [paged_ops.py](src/minserve/kernels/paged_ops.py) and [kv_cache.py](src/minserve/kv_cache.py). Regenerate with `python -m benchmarks.bench_m7_quant --device cuda --run-model`.

- **Weights:** `6.17 GB → 2.05 GB` (**3.01x** reduction, `66.7%` saved; embeddings, `lm_head`, norms, and biases stay `bfloat16`).
- **KV pool:** `0.70 GB → 0.36 GB` (**1.94x** capacity, `48.4%` saved including `float32` scales).

**NVIDIA L4 (`sm_89`)** — `prompt=64`, `decode=128`, CUDA Graphs (`long_b16_p1024`: `B=16`, `prompt=1024`) ([l4_m7_quant.json](results/l4_m7_quant.json)):

| Case | `bf16` (`tok/s`) | `w4a16 + bf16kv` | `w4a16 + int8kv` | `w4a16 + fp8kv` | Best vs `bf16` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 39.5 | **97.5** (`9.97 ms`) | 97.4 | 97.0 | **2.47x** |
| `B=4` | 153.9 | 370.7 (`10.29 ms`) | **373.7** | 372.5 | **2.43x** |
| `B=8` | 303.1 | 707.5 (`10.63 ms`) | 713.3 | **713.7** | **2.35x** |
| `B=16` | 583.2 | 1,287.7 (`11.31 ms`) | **1,297.6** | 1,292.4 | **2.23x** |
| `B=32` | 1,047.9 | 2,149.3 (`12.87 ms`) | 2,180.1 | **2,184.4** | **2.08x** |
| `long_b16_p1024` | 364.3 | 520.7 | **530.7** | 528.4 | **1.46x** |

**NVIDIA A100-80GB (`sm_80`)** — `int8` KV (`fp8` requires `sm >= 8.9`) ([a100_m7_quant.json](results/a100_m7_quant.json)):

| Case | `bf16` (`tok/s`) | `w4a16 + bf16kv` | `w4a16 + int8kv` | Best vs `bf16` |
| :--- | ---: | ---: | ---: | ---: |
| `B=1` | 169.9 | **200.9** (`4.67 ms`) | 199.3 (`4.71 ms`) | **1.18x** |
| `B=4` | 718.6 | **775.7** (`4.80 ms`) | 771.2 (`4.85 ms`) | **1.08x** |
| `B=8` | 1,403.2 | **1,509.6** (`4.94 ms`) | 1,495.4 (`5.00 ms`) | **1.08x** |
| `B=16` | 2,635.2 | **2,807.5** (`5.31 ms`) | 2,786.7 (`5.37 ms`) | **1.07x** |
| `B=32` | 4,634.3 | 4,590.8 (`6.37 ms`) | 4,565.5 (`6.40 ms`) | 0.99x |
| `long_b16_p1024` | 1,358.6 | **1,361.4** | 1,292.8 | 1.00x |

Both `B=1` headline rates use BF16 KV. A100 reached `200.9 tok/s` with BF16 KV and `199.3` with INT8 KV. L4 reached `97.5 tok/s` with BF16 KV and `97.0` with FP8 KV.

> On L4, `B=1` hits `100.3 tok/s` pure decode (`2.06x` past the `48.6 tok/s` BF16 HBM ceiling), and 8-bit KV beats BF16 KV from `B=4` through `B=32` and on `long_b16_p1024`. On A100-80GB, `B=1` hits `214.1 tok/s` pure decode (`120.7%` of `vLLM 0.35.0`). INT8 KV saves `48.4%` of KV memory on A100 at a small latency cost. ChatML prompts stay coherent across all modes, though AWQ/GPTQ is needed for general 4-bit fidelity.

Triton's `st.shared::cta.b16` and `ldmatrix` layout conversion is a possible bottleneck on A100. Confirming it requires Nsight Compute and SASS profiling.

On A100, isolated L2-flushed `M=1` linear timings across 36 layers sum to `4.719 ms`, more than the integrated `4.670 ms` TPOT. The Amdahl estimates of `297` and `441 tok/s` are illustrative until an integrated trace measures each operator's share of decode time.

---

### Full Progression & Microbenchmarks

<details>
<summary><strong>M1–M5 Progression: Single-request decode, CUDA Graph sweep & Speculative decoding (L4)</strong></summary>

At `B=1`, the analytical L4 BF16 HBM ceiling is `48.6 tok/s` (`20.58 ms/tok`). Regenerate with `bench_m1_baseline`, `bench_m4_cudagraph_vllm`, and `bench_m5_speculative`.

| Engine configuration | Decode (`tok/s`) | TPOT (`ms`) | HBM ceiling (%) | Artifact |
| :--- | ---: | ---: | ---: | :--- |
| HuggingFace `transformers.generate` | 25.5 | 39.18 | 52.5% | [m1_l4_baseline.json](results/m1_l4_baseline.json) |
| `MinimalEngine` eager | 28.7 | 34.89 | 59.0% | [m1_l4_baseline.json](results/m1_l4_baseline.json) |
| `PagedEngine` with Triton (`B=1`) | 28.0 | 35.68 | 57.7% | [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) |
| `PagedEngine` + Triton + CUDA Graphs (`B=1`) | 37.3 | 26.79 | 76.9% | [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) |
| `SpeculativeEngine` (`Qwen2.5-0.5B`, `K=6`, mean) | 47.4 | 21.10 | 97.5% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (`Qwen2.5-0.5B`, `K=6`, RAG) | 56.8 | 17.62 | 116.9% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (N-gram `n=3`, `K=5`, mean) | 43.9 | 22.80 | 90.4% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |
| `SpeculativeEngine` (N-gram `n=3`, `K=5`, RAG) | 57.0 | 17.56 | 117.3% | [m5_l4_speculative.json](results/m5_l4_speculative.json) |

On open-ended chat (`28.7%` acceptance at `K=6`), neural drafting drops to `32.3 tok/s` vs the `36.8 tok/s` CUDA Graph baseline.

**Pure-decode CUDA Graph batch sweep** (`64`-token prompts, `64` decode steps, [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json)):

| Batch | Eager (`tok/s`) | CUDA Graph (`tok/s`) | Speedup | Graph TPOT (`ms`) | L4 roofline (`tok/s`) | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.0 | 37.3 | 1.33x | 26.79 | 48.6 | 76.9% |
| 2 | 56.6 | 71.2 | 1.26x | 28.08 | 97.1 | 73.3% |
| 4 | 111.0 | 144.1 | 1.30x | 27.77 | 194.0 | 74.3% |
| 8 | 223.5 | 283.6 | 1.27x | 28.21 | 387.1 | 73.3% |
| 16 | 441.2 | 547.9 | 1.24x | 29.20 | 770.7 | 71.1% |

</details>

<details>
<summary><strong>Pre-M6 Baselines (v0.1.0 vs vLLM) & Shared-Prefix Serving (M3/M4)</strong></summary>

**Pre-M6 L4 vs `vLLM 0.35.0`** ([l4_vllm_comparison.json](results/l4_vllm_comparison.json)):

| Batch | `minserve` eager | `minserve` graph | `vLLM 0.35.0` | Share of `vLLM` | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.3 | 36.9 | 39.1 | 94.5% | 76.5% |
| 4 | 113.1 | 141.3 | 151.0 | 93.6% | 74.0% |
| 8 | 220.7 | 274.7 | 296.7 | 92.6% | 72.7% |
| 16 | 421.8 | 515.3 | 572.4 | 90.0% | 70.4% |
| 32 | 781.1 | 876.8 | 1,019.2 | 86.0% | 63.0% |

Shared-prefix burst: `677.3 tok/s` eager / `730.8 tok/s` graph (`73.0%` of `vLLM`).

**Pre-M6 A100-80GB vs `vLLM 0.35.0`** ([a100_vllm_comparison.json](results/a100_vllm_comparison.json)):

| Batch | `minserve` eager | `minserve` graph | `vLLM 0.35.0` | Share of `vLLM` | HBM ceiling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.5 | 119.7 | 166.4 | 71.9% | 37.4% |
| 4 | 116.3 | 469.7 | 665.3 | 70.6% | 37.5% |
| 8 | 223.4 | 874.6 | 1,313.2 | 66.6% | 35.8% |
| 16 | 439.7 | 1,521.2 | 2,487.7 | 61.1% | 32.6% |
| 32 | 833.2 | 2,512.3 | 4,614.1 | 54.4% | 29.4% |
| 64 | 1,503.3 | 3,675.1 | 7,945.4 | 46.3% | 24.3% |

Shared-prefix burst: `706.2 tok/s` eager / `1,609.9 tok/s` graph (`38.1%` of `vLLM`).

**Shared-prefix Poisson serving** (`16` reqs @ `10 req/s`, `256`-token shared prefix, `24`–`48` suffix, `48` output):

In [m3_l4_paged.json](results/m3_l4_paged.json) (`max_num_seqs=8`, `chunk_budget=128`, `num_blocks=256`):

| Policy | Output (`tok/s`) | TTFT p50 (`ms`) | TTFT p99 (`ms`) | TPOT p50 (`ms`) | Prefix hit (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `M2 Slot + Chunked` | 97.9 | 746.9 | 4,061.9 | 70.1 | 0.0% |
| `M3 Paged + Triton` | 158.6 | 638.1 | 2,456.2 | 41.6 | 0.0% |
| `M3 Paged + Radix` | 196.5 | 163.0 | 1,503.0 | 36.0 | 83.1% |

In [m4_l4_cudagraph.json](results/m4_l4_cudagraph.json) (`max_num_seqs=16`, `chunk_budget=256`, `num_blocks=512`):

| Policy | Output (`tok/s`) | TTFT p50 (`ms`) | TPOT p50 (`ms`) | Prefix hit (%) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `M3 Paged + Radix` (eager) | 295.3 | 96.0 | 38.5 | 83.1% | 62 scheduler steps |
| `M4 Paged + Radix + CUDA Graph` | 334.4 | 88.1 | 33.1 | 83.1% | 53 graph replays |
| `M4 HTTP SSE` (async client) | 317.8 | n/a | n/a | 96.9% | `1,611.9 ms` e2e p50 |

</details>

<details>
<summary><strong>Triton Kernel Parity & Microbenchmarks (M3, M6, M7)</strong></summary>

- **M3 PagedAttention & RoPE** ([m3_l4_paged.json](results/m3_l4_paged.json)): `42/42` checks passed (`max_diff` `2.26e-6` `fp32`, `3.91e-3` `bf16`). At `B=16`, `ctx=1024`, `paged_decode_attention` ran in `0.169 ms` vs `3.318 ms` PyTorch SDPA (`19.65x`).
- **M6 Fusion, Split-K Decode & Batched Prefill** ([bench_m6_fusion.py](benchmarks/bench_m6_fusion.py)): `126/126` CUDA checks passed on both L4 ([l4_m6_kernels.json](results/l4_m6_kernels.json)) and A100 ([a100_m6_kernels.json](results/a100_m6_kernels.json)) (`max_diff` `3.22e-6` `fp32`, `0.0625` `bf16` = 1 ULP on `fused_silu_mul`).
  - L4 `bf16`: decode `0.154 ms` (`B=1, ctx=2048`, `1.92x`) and `0.149 ms` (`B=16, ctx=1024`, `23.40x`); prefill `0.150 ms` (`B=64, q_len=64`, `95.58x`) and `0.246 ms` (`Prefix32`, `51.58x`).
  - A100 `bf16`: decode `0.158 ms` (`B=1, ctx=2048`, `1.84x`) and `0.149 ms` (`B=16, ctx=1024`, `23.14x`); prefill `0.143 ms` (`B=64, q_len=64`, `103.37x`) and `0.227 ms` (`Prefix32`, `56.09x`).
- **M7 W4A16 & 8-bit KV** (`128 MiB` L2-flushed CUDA-Graph microbenchmarks):
  - L4 ([l4_m7_quant.json](results/l4_m7_quant.json)): `180/180` checks passed (`8.34e-6` `fp32`, `0.03125` `bf16`, `max_kv_ulp_diff=1`). `W4A16` beat `bf16` `F.linear` by `2.41x–3.09x` (`M=1`), `2.48x–3.70x` (`M=4`), `2.48x–3.52x` (`M=16`), and `2.04x–3.83x` (`M=64`), while `M=512` (`dequantize_w4a16` + cuBLAS) ran at `0.62x–0.87x`. At `ctx=2048`, 8-bit KV decode improved `0.026 → 0.020 ms` (`1.25x`, `B=1`) and `0.187 → 0.134 ms` (`1.40x`, `B=16`).
  - A100 ([a100_m7_quant.json](results/a100_m7_quant.json)): `144/144` checks passed (`3.81e-6` `fp32`, `0.03125` `bf16`, `max_kv_ulp_diff=0`, `fp8_guard_verified=True`). `4 MiB` L2-bounded Split-K beat `bf16` on `qkv_proj` (`1.24x` at `M=1`, `1.44x` at `M=16`), `o_proj` (`1.06x`), `gate_up_proj` (`0.054` vs `0.079 ms`, `1.45x`), and `down_proj` (`0.042` vs `0.061 ms`, `1.46x`).

</details>

---

## Repository layout

`7,119` lines across `17` Python modules in `src/minserve/`; `96` CPU tests across `9` files in `tests/`.

| Path | Responsibility |
| :--- | :--- |
| [src/minserve/config.py](src/minserve/config.py) | `ModelConfig`, `PRESET_CONFIGS` (Qwen2 / Qwen2.5 / Qwen3) |
| [src/minserve/model.py](src/minserve/model.py) | `QwenForCausalLM`, packed `qkv_proj` / `gate_up_proj`, `quantize_w4a16`, RoPE cache, `safetensors` loader |
| [src/minserve/kv_cache.py](src/minserve/kv_cache.py) | `ContiguousKVCache`, `SlotKVCache`, `PagedKVCache` (`auto`, `fp8`, `int8`) |
| [src/minserve/block_manager.py](src/minserve/block_manager.py) | `BlockManager`, `RadixNode` with LRU leaf eviction and prefix dedup |
| [src/minserve/sequence.py](src/minserve/sequence.py) | `Sequence`, `SequenceStatus`, TTFT / TPOT accounting |
| [src/minserve/scheduler.py](src/minserve/scheduler.py) | `Scheduler`, `PagedScheduler` (chunked prefill, LIFO preemption, `kv_cache_dtype`) |
| [src/minserve/cudagraph.py](src/minserve/cudagraph.py) | `CUDAGraphRunner` (bucket padding, pinned staging, `replay_from_lists`, `slot_mapping = -1` guard) |
| [src/minserve/engine.py](src/minserve/engine.py) | `MinimalEngine`, `ContinuousEngine`, `PagedEngine` |
| [src/minserve/sampler.py](src/minserve/sampler.py) | `SamplingParams`, `logits_to_probs`, `sample_next_token`, `sample_batch` |
| [src/minserve/server.py](src/minserve/server.py) | `AsyncPagedEngine`, OpenAI `/v1/completions` and `/v1/chat/completions` SSE server |
| [src/minserve/speculative.py](src/minserve/speculative.py) | `SpeculativeEngine`, `NeuralDraftProposer`, `NgramDraftProposer`, `verify_draft_tokens` |
| [src/minserve/roofline.py](src/minserve/roofline.py) | `HARDWARE_SPECS`, `w4a16_weight_bytes`, decode/prefill roofline analysis |
| [src/minserve/kernels/fused_ops.py](src/minserve/kernels/fused_ops.py) | Triton + PyTorch `rms_norm`, `fused_add_rms_norm`, `fused_silu_mul` |
| [src/minserve/kernels/paged_ops.py](src/minserve/kernels/paged_ops.py) | `fused_rope_and_kv_write`, Split-K `paged_decode_attention`, `paged_prefill_attention` (`fp8`/`int8` KV) |
| [src/minserve/kernels/w4a16_ops.py](src/minserve/kernels/w4a16_ops.py) | `pack_w4a16_weight`, `dequantize_w4a16`, `w4a16_linear`, `W4A16Linear` (Triton GEMM + cuBLAS prefill) |
| [benchmarks/](benchmarks/) | `roofline_report.py`, `bench_m1_baseline.py`–`bench_m7_quant.py`, `bench_vllm_comparison.py` |
| [tests/](tests/) | `96` CPU unit, parity, and statistical tests |

---

## Supported scope

- **Supported:** Single-file and sharded HuggingFace `safetensors` checkpoints for `Qwen2`, `Qwen2.5`, and `Qwen3` (GQA, optional QK-Norm, tied/untied embeddings); symmetric RTN `W4A16` body weights; dynamic `fp8` (`sm >= 8.9`) and `int8` (all CUDA GPUs) paged KV cache; CPU (`float32`) and single-GPU CUDA (`float32`, `float16`, `bfloat16`).
- **Out of scope:** Multi-GPU tensor parallelism, `FP8` weights, AWQ/GPTQ activation-aware calibration, and piecewise CUDA Graphs for mixed prefill steps.
