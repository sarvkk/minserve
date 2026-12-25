# Designing minserve for CPU-first verification and single-GPU profiling

`minserve` separates correctness verification from GPU performance profiling. Every scheduler transition, Radix block invariant, CUDA Graph padding path, and Triton kernel has a pure-PyTorch reference path that runs on CPU.

The local environment installs a 212 MB CPU-only PyTorch wheel and runs `96` unit, parity, and statistical tests against HuggingFace `transformers` on a 2-layer tiny config. Remote NVIDIA L4 and A100-80GB GPU sessions run only for Triton compilation, CUDA Graph capture, and real-weight benchmarks on `Qwen/Qwen2.5-3B-Instruct`.

## What the L4 roofline predicted and what actually happened

On an NVIDIA L4 (`24 GB` VRAM, `300 GB/s` HBM bandwidth, `121 TFLOP/s` dense FP16), the ridge point sits at `403.3 FLOPs/byte`. Dense FP16 or `bfloat16` decoding at batch size `1` needs `1` to `2 FLOPs/byte`. You spend almost the entire step reading `6.17 GB` of `Qwen2.5-3B` weights out of HBM.

Before writing any CUDA or Triton code, [roofline.py](../src/minserve/roofline.py) put the `B=1` ceiling at `48.6 tok/s` (`20.58 ms` per token). On the first real L4 run in [m1_l4_baseline.json](../results/m1_l4_baseline.json), our clean PyTorch loop hit `28.7 tok/s` (`59.0%` of ceiling) while HuggingFace `transformers.generate` hit `25.5 tok/s` (`52.5%`). Neither implementation was anywhere near hardware limits. Roughly `14.3 ms` per token went into eager Python and CUDA kernel dispatch across 36 layers.

Capturing the pure-decode forward pass into CUDA Graphs closed half of that gap at once. In [m4_l4_cudagraph.json](../results/m4_l4_cudagraph.json), `B=1` jumped from `28.0 tok/s` eager to `37.3 tok/s` (`26.79 ms` TPOT, `76.9%` of HBM ceiling), recovering `8.9 ms` per token. Batching amplified the gain along the flat memory-bound curve. At `B=16`, TPOT barely moved to `29.20 ms` while aggregate throughput reached `547.9 tok/s` (`71.1%` of the `770.7 tok/s` roofline).

The remaining `23%` below `48.6 tok/s` comes from three places. First, `RMSNorm`, `SwiGLU`, and `o_proj` still launch as separate PyTorch kernels inside the captured graph. Second, real `bfloat16` GEMV kernels rarely sustain above `80%` to `85%` of peak L4 memory bandwidth. Third, our paged attention kernel assigns one thread block per head and sequence, without splitting long contexts across SMs.

## Block-aligned Radix caching and the trailing-token rule

I picked a block-aligned trie keyed by `tuple[int, ...]` in [block_manager.py](../src/minserve/block_manager.py) instead of a hash chain. Hash chains save a few pointer hops, but a trie gives zero hash collisions, direct parent links for leaf-only LRU eviction, and an easy invariant checker. When a leaf node reaches `ref_count == 0`, it enters `_evictable_lru`. Any active sequence sharing a prefix holds positive `ref_count` on every ancestor back to the root, so eviction can never cut off a live child.

The subtler rule in `match_prefix` is the trailing-token guard:

```python
max_full_blocks = (len(token_ids) - 1) // self.block_size
```

If a prompt's length is an exact multiple of `block_size` (`16` tokens) and hits `100%` in the cache, skipping the entire forward pass leaves no hidden state and no logits to sample the first generated token. Writing that final token back into the shared block would corrupt the cache for other requests. Stopping at `(len(token_ids) - 1) // block_size` guarantees at least one trailing token always executes in forward and writes to a private block.

On the scheduler side in [scheduler.py](../src/minserve/scheduler.py), adopting a single `num_computed_tokens` invariant removed the split state machine between prefill, chunked prefill, prefix hits, decode, and preemption. A preempted request keeps its generated `output_ids`, frees its physical blocks back to the Radix pool, resets `num_computed_tokens` to `0`, and re-enters waiting. When rescheduled, it automatically reuses any surviving prefix blocks and recomputes only the uncached tail.

## Two Triton kernels and the bfloat16 rounding trap

Swapping the M2 slot pool for `(num_blocks, num_kv_heads, block_size, head_dim)` in [kv_cache.py](../src/minserve/kv_cache.py) initially looked expensive in eager PyTorch. Gathering scattered blocks back into contiguous tensors before SDPA took `3.318 ms` at `B=16` and `ctx=1024`. Writing `_paged_decode_attn_kernel` with online softmax in [paged_ops.py](../src/minserve/kernels/paged_ops.py) dropped that kernel to `0.169 ms` (`19.65x` faster). Combined with Radix prefix reuse (`83.1%` hit rate on a 256-token shared prompt), serving throughput in [m3_l4_paged.json](../results/m3_l4_paged.json) doubled from `97.9 tok/s` to `196.5 tok/s`, while p50 TTFT fell from `746.9 ms` to `163.0 ms`.

The first Colab run of `verify_triton_kernels` failed on `fused_rope_and_kv_write` in `bfloat16` with a `0.03125` difference at `T=128`. Both kernels had compiled cleanly and passed `float32` within `2.26e-6`. The cause was precision order, not indexing. The Triton kernel upcast `q`, `k`, `cos`, and `sin` to `tl.float32`, computed the rotation, and rounded to `bfloat16` once on store. My PyTorch reference multiplied and added directly in `bfloat16`, introducing two extra intermediate roundings. For standard normal tensors whose tails cross `4.0`, one ULP in `bfloat16` (7 mantissa bits) is `2^-5 = 0.03125`. Computing RoPE in `torch.float32` inside `fused_rope_and_kv_write_ref` matched real model behavior and brought all `42` Triton checks within `3.91e-3` in `bfloat16`.

## Making CUDA Graphs safe on ragged decode batches

CUDA Graph capture replays fixed device pointers and static shapes. Two things in a continuous-batching engine violate that contract out of the box:

1. Padded batch slots need a write guard. When 3 active sequences pad up to bucket size `4`, the fourth slot cannot pass `slot_mapping = 0` or `context_lens = 1` without overwriting physical block `0` in the KV cache. I added a `slot < 0` sentinel skip in both the Triton scatter kernel and the PyTorch reference, and paired it with `slot_mapping = -1` and `context_lens = 0` in [cudagraph.py](../src/minserve/cudagraph.py).
2. Host-to-device index tensors fail stream capture. Mixed prefill and decode batches select final-token hidden states using `torch.tensor(meta.sample_indices, device=hidden.device)`. During pure-decode steps, every row is a token to sample, so `sample_all_tokens = True` skips indexing inside `forward_paged` completely.

Fixed-batch decode benchmarks also pass `SamplingParams(ignore_eos=True)` in [sampler.py](../src/minserve/sampler.py) and assert `stats.num_decode_seqs == batch_size` on every timed step in [bench_m4_cudagraph_vllm.py](../benchmarks/bench_m4_cudagraph_vllm.py) so an early EOS token on a synthetic prompt cannot shrink the active batch mid-sweep.

Async HTTP and SSE framing added modest overhead. Driving the full 16-request workload concurrently through FastAPI in [server.py](../src/minserve/server.py) sustained `317.8 tok/s` compared with `334.4 tok/s` in-process (roughly `5%`).

## When speculative decoding beats the roofline and when it loses

In [speculative.py](../src/minserve/speculative.py), pairing `Qwen/Qwen2.5-0.5B-Instruct` as the draft model with `Qwen/Qwen2.5-3B-Instruct` as the target required two design choices. First, both the draft and target runners use `CUDAGraphRunner` at `B=1` (`batch_sizes=(1,)`) and `PagedKVCache` with an O(1) `kv_len` rewind cursor. Without CUDA Graphs on the 24-layer `0.5B` draft model, Python launch overhead across `K=6` draft steps would exceed the target verify cost. Second, `NeuralDraftProposer` tracks what it last fed via `tokens[runner.kv_len :]`. That single slice handles initial prefill, partial rejection, and the `2`-token catchup `[d_K, bonus_tok]` when all `K` draft tokens pass.

The L4 numbers in [m5_l4_speculative.json](../results/m5_l4_speculative.json) show how much task entropy governs speculative decoding at `K=6`:

- Coding (`LRUCache` generation) hits `65.6%` acceptance and `4.88` tokens per round, reaching `53.1 tok/s` (`1.44x` over the `37.0 tok/s` CUDA Graph baseline).
- RAG (`PagedAttention` summary) hits `77.0%` acceptance and `5.52` tokens per round, reaching `56.8 tok/s` (`1.56x` over `36.4 tok/s`).
- Open-ended chat drops to `28.7%` acceptance and `2.65` tokens per round, slowing down to `32.3 tok/s` (`0.88x` compared with `36.8 tok/s`).

On structured coding and RAG prompts, neural speculative decoding breaks past L4's `48.6 tok/s` single-stream HBM ceiling because one `6.17 GB` weight read verifies up to `7` tokens at once. On open-ended chat, drafting `6` tokens took `1607.1 ms` only to yield `2.65` accepted tokens per round, making speculation slower than plain `B=1` CUDA Graph decoding.

Zero-VRAM N-gram drafting in `NgramDraftProposer` turned out to be the safer default for mixed workloads. On RAG, it copied phrases straight from context at `72.8%` acceptance (`3.3 ms` total draft cost) and matched neural drafting at `57.0 tok/s`. On chat, when no 3-gram matched, `k_actual == 0` fell back to the target's `B=1` CUDA Graph and finished at `37.5 tok/s` (`1.02x` over baseline) with zero VRAM overhead.

Stochastic rejection sampling exposed a concrete bottleneck. Our `verify_draft_tokens` implementation matches the target distribution on CPU within `0.01` total variation distance over `40,000` trials, and at `temperature=0.7` (`K=4`) on L4 it kept `64.2%` mean acceptance (`87.5%` on RAG). Yet throughput fell from `42.1 tok/s` greedy to `31.0 tok/s` stochastic. Sorting the full `151,936`-entry vocabulary for `top_p` on every single draft token inflated draft time from `1197.8 ms` to `1953.5 ms` on coding and from `1334.5 ms` to `2721.9 ms` on chat.

On greedy parity, `float32` CPU tests match HuggingFace `Qwen2ForCausalLM` token for token, and RAG matches baseline CUDA Graph identically on L4 in `bfloat16`. Coding (`diff@80`) and chat (`diff@61` and `diff@106`) drift in `bfloat16` because baseline runs 1-token decode through Triton `paged_decode_attention` while target verification runs `K + 1` tokens through `gather_sequence_kv` and PyTorch SDPA. One ULP on a near-tie logit eventually flips an argmax after 60 to 100 steps.

## Where minserve lands against vLLM 0.35.0

To compare against `vLLM` without dependency conflicts, [bench_vllm_comparison.py](../benchmarks/bench_vllm_comparison.py) writes one deterministic token-ID workload file, runs `minserve` and `vLLM 0.35.0` in isolated processes and virtual environments, and merges both JSON outputs. The same harness ran on NVIDIA L4 ([l4_vllm_comparison.json](../results/l4_vllm_comparison.json)) and NVIDIA A100-80GB ([a100_vllm_comparison.json](../results/a100_vllm_comparison.json)).

On L4, `minserve` with CUDA Graphs reaches `94.5%` of `vLLM` at `B=1` and stays between `86.0%` and `93.6%` through `B=32`. On the 32-request shared-prefix burst, `minserve` reaches `73.0%` of `vLLM` (`730.8` compared with `1000.6 tok/s`, `88.2%` prefix hit rate). Full per-batch tables live in [README.md](../README.md).

On A100-80GB (`2039 GB/s` HBM2e, `6.8x` the L4 bandwidth), the same workload exposes every unfused layer that L4 memory bandwidth hid:

- Eager `B=1` throughput stays flat at `29.5 tok/s` on A100-80GB compared with `29.3 tok/s` on L4 (`33.9 ms` per token). Python and CUDA launch overhead (`~31 ms`) hides the entire `6.8x` bandwidth jump.
- CUDA Graphs deliver a `4.06x` end-to-end speedup at `B=1` on A100-80GB (`29.5` to `119.7 tok/s`, with pure decode at `123.3 tok/s` and `8.11 ms` TPOT). The same harness gains `1.26x` end-to-end on L4 (`29.3` to `36.9 tok/s`). At `B=64` on A100-80GB, `minserve` reaches `3675.1 tok/s` end-to-end (`4889.0 tok/s` pure decode, `13.09 ms` TPOT).
- Relative throughput against `vLLM 0.35.0` drops from `94.5%` on L4 to `71.9%` on A100-80GB at `B=1`. It narrows further to `54.4%` at `B=32`, `46.3%` at `B=64`, and `38.1%` on the 32-request shared-prefix burst.

Amdahl's Law explains the cross-GPU drop. Streaming `6.17 GB` of `bfloat16` weights plus a `128`-token KV cache takes at least `20.59 ms` on L4 (`48.6 tok/s` ceiling). On A100-80GB, that floor drops to `3.03 ms` (`330.1 tok/s` ceiling). Even `vLLM` reaches only `50.4%` of that ceiling end-to-end at `B=1` (`166.4 tok/s`) because 3B GEMVs under-fill 108 SMs.

The per-token end-to-end gap to `vLLM` at `B=1` is `1.49 ms` on L4 (`27.08 ms` compared with `25.59 ms`, `5.5%` of total time). On A100-80GB, that gap grows to `2.35 ms` (`8.36 ms` compared with `6.01 ms`, `28.1%` of total time), and pure-decode TPOT (`8.11 ms`) still sits `2.10 ms` above `vLLM` end-to-end latency. Unfused `RMSNorm`, residual addition, `SwiGLU`, and separate QKV and gate-up projections dominate once HBM traffic drops to `3 ms`.

Prefill adds a second bottleneck at large batch sizes. At `B=64` on A100-80GB, eager prefill consumes `0.57 s` (`25.4%`) of the `2.23 s` total. On the shared-prefix burst, `63` graph decode replays take about `0.67 s` out of `1.272 s`. Nearly half the burst sits in eager chunked-prefill steps, whereas `vLLM` finishes in `0.485 s` with piecewise CUDA Graphs and fused variable-length attention.

On greedy token parity over the first 32 output tokens, `minserve` matched `vLLM` on `2` of `5` batch sizes on L4 (`B=8` and `B=16`) and on `4` of `6` batch sizes on A100-80GB (`B=4`, `B=16`, `B=32`, and `B=64`). Uniformly random synthetic token IDs produce flat logit distributions where a one-ULP `bfloat16` reduction order difference between separate and fused projections flips argmax ties early.

## Closing the gap with M6 fusion, batched sampling, and ragged Triton prefill

Four concrete bottlenecks caused the gap to `vLLM 0.35.0`. M6 fixes each one while keeping CPU reference parity:

- [fused_ops.py](../src/minserve/kernels/fused_ops.py) adds Triton `rms_norm`, pure `fused_add_rms_norm`, and `fused_silu_mul`. [model.py](../src/minserve/model.py) packs `qkv_proj` and `gate_up_proj` at load time, precomputes static `cos_cache` and `sin_cache` tables, and chains residual additions across layers.
- [paged_ops.py](../src/minserve/kernels/paged_ops.py) groups all `NUM_KV_GROUPS` query heads per KV head in `paged_decode_attention` to stop redundant KV reads. It uses a static Split-K count keyed only on `(bsz, num_kv_heads)` so CUDA Graph capture stays valid across dynamic context lengths.
- Batched `paged_prefill_attention` replaces the per-sequence gather and SDPA loop. On L4 in `bfloat16` ([l4_m6_kernels.json](../results/l4_m6_kernels.json)), prefill attention runs `95.58x` faster than the PyTorch reference at `B=64`, `q_len=64` (`0.150 ms`) and `51.58x` faster on `Prefix32` (`0.246 ms`).
- [sampler.py](../src/minserve/sampler.py) replaces serial per-row `.item()` calls with `sample_batch` (one GPU kernel and one bulk `.tolist()` transfer) and skips full-vocab sorting when `top_k` is set. [cudagraph.py](../src/minserve/cudagraph.py) stages decode metadata in pinned host buffers via `replay_from_lists` with an event guard before overwriting host staging.

On L4 ([l4_m6_minserve.json](../results/l4_m6_minserve.json)), `minserve` with CUDA Graphs moved from `94.5%` to `86.0%` of `vLLM 0.35.0` up to `100.7%` to `101.5%` across `B=1` through `B=32`. On the 32-request shared-prefix burst, throughput jumped from `730.8` to `992.8 tok/s` (`99.2%` of `vLLM`).

On A100-80GB ([a100_m6_minserve.json](../results/a100_m6_minserve.json), [a100_m6_kernels.json](../results/a100_m6_kernels.json)), `B=1` jumped `1.43x` from `119.7` to `171.5 tok/s` (`5.69 ms` TPOT, `53.3%` HBM, `103.0%` of `vLLM 0.35.0`). At `B=64`, throughput jumped `2.26x` from `3675.1` to `8289.3 tok/s` (`6.94 ms` TPOT, `9223.5 tok/s` pure decode, `104.3%` of `vLLM`). Prefill time at `B=64` dropped from `0.567 s` (`25.4%`) to `0.107 s` (`10.8%`). Across `B=1` through `B=64`, M6 reached `103.0%` to `109.0%` of the `vLLM 0.35.0` reference in [a100_vllm_comparison.json](../results/a100_vllm_comparison.json) with `eager_graph_parity=True` on all `6` batch sizes. On the 32-request shared-prefix burst, throughput jumped `2.42x` from `1609.9` (`1.272 s`, `38.1%`) to `3903.8 tok/s` (`0.525 s`, `92.4%` of `vLLM`). About `0.132 s` (`25.1%`) remains in eager chunked-prefill steps.

## Breaking past the bfloat16 HBM ceiling with W4A16 and 8-bit KV (M7)

Once M6 eliminated dispatch stalls and unfused layer ops, single-request decode again became bounded by reading `6.17 GB` of `bfloat16` weights per token. [w4a16_ops.py](../src/minserve/kernels/w4a16_ops.py) adds symmetric unsigned-offset INT4 weight-only quantization (`group_size=128` by default, keeping embeddings, `lm_head`, norms, and attention biases in `bfloat16`), cutting resident `Qwen2.5-3B` weights to `2.05 GB` (`3.01x`).

Three implementation details govern correctness and occupancy:

- Packed weights use a transposed `(K // 8, N)` `int32` layout (`N`-contiguous) so warp loads across output columns coalesce cleanly. Packing uses `torch.bitwise_or` rather than summation to avoid signed bit-31 overflow.
- Small `M` GEMVs (`M <= 8`) on large-`K` projections (`down_proj`, `K=11008`) under-fill GPU SMs without Split-K. `_select_split_k` uses static shapes and the device SM count. On 108 SMs at `M=1`, `gate_up_proj` runs unsplit (344 CTAs) and `down_proj` uses three splits (96 CTAs). Splits preserve whole groups and tiles. With 128 weights per group, two 64-wide dots accumulate in FP32 before one scale multiply.
- Triton `float8e4nv` casts require Ada or Hopper (`sm >= 8.9`) and fail to compile on Ampere A100 (`sm_80`). [paged_ops.py](../src/minserve/kernels/paged_ops.py) gates `fp8` KV caches behind `check_fp8_triton_support` and adds symmetric per-token-per-head `int8` KV with identical `1.94x` compression (`48.4%` VRAM saved including `float32` scales) that runs on every CUDA GPU. `int8` quantization uses round-half-away-from-zero in both PyTorch and Triton, and attention kernels dequantize through `tl.float32` before casting to the query dtype.

The initial L4 run used a scalar `float32` `M=1` GEMV, Split-K on narrow projections (`qkv_proj`, `o_proj`), and inline INT4 unpacking at large `M`. On `NVIDIA A100-SXM4-40GB` (`sm_80`, `1,555 GB/s` HBM2, `19.5 TFLOP/s` non-TF32 `float32`), that v1 design became ALU-bound at `M=1` (`7.36 ms` vs `6.41 ms` for `bfloat16`, `0.87x`), launched `108` Split-K reduction kernels per step, and doubled prefill latency at `B=64` (`0.106 s` to `0.237 s`), whereas `B=4` entered Tensor Core `tl.dot` and finished `1.91 ms` faster per step than `B=1` (`5.45 ms`, `1.13x`). Standalone microbenchmarks also hit L2-cache and eager-launch artifacts (`48 MB` L4 L2 and Python's roughly `115 us` eager Split-K launch gap), which switching [bench_m7_quant.py](../benchmarks/bench_m7_quant.py) to CUDA-Graph-captured timing with a `128 MiB` L2 flush removed.

The redesigned [w4a16_ops.py](../src/minserve/kernels/w4a16_ops.py) deletes the scalar GEMV, routes all `1 <= M < 128` through Tensor Core `_w4a16_gemm_kernel` (`BLOCK_M=16`, factoring `group_size=128` scales outside `tl.dot`, `num_warps=4`, `num_stages=3`), disables Split-K when `K < 4096` to eliminate `72` redundant reduction launches per step, and adds Triton `dequantize_w4a16` plus cuBLAS for `M >= 128`.

In [l4_m7_quant.json](../results/l4_m7_quant.json), all `166` CUDA checks passed (`8.34e-6` `float32`, `0.03125` `bfloat16`, `max_kv_ulp_diff=1` for `int8` and `fp8`, covering `dequantize_w4a16`, `M=0` to `256`, and `group_size=8`). Single-request L4 throughput reached `85.3 tok/s` (`87.1 tok/s` pure decode, `11.48 ms` TPOT, `2.16x` vs `bfloat16`, exceeding the `48.6 tok/s` `bfloat16` HBM ceiling). Adding `dequantize_w4a16` plus cuBLAS cut `long_b16_p1024` prefill from `2.961 s` to `2.376 s` (`20%` faster, lifting e2e from `1.18x` to `1.35x` with `fp8` KV). On L4, `block_n=32, block_k=128` traded roughly `4%` on `B=4` to `B=16` decode (`11.66 ms` vs `11.13 ms` at `B=4`) against higher N-block parallelism for A100's 108 SMs. ChatML formatting restored coherent sanity answers across all four modes, while AWQ or GPTQ remains necessary for general 4-bit fidelity.

Re-running the tuned kernel on NVIDIA A100-80GB (`sm_80`, `2039 GB/s` HBM2e, [a100_m7_quant.json](../results/a100_m7_quant.json)) passed all `130` CUDA checks (`3.81e-6` `float32`, `0.03125` `bfloat16`, bit-exact `int8` KV with `max_kv_ulp_diff=0`, and `fp8_guard_verified=True` across all public Triton entrypoints). Routing `M=1` onto Tensor Cores raised `B=1` to `176.9 tok/s` e2e (`185.7 tok/s` pure decode, `5.38 ms` TPOT, `1.035x` vs `bfloat16`, and `106.3%` of `vLLM 0.35.0` at `166.4 tok/s`), and `dequantize_w4a16` plus cuBLAS recovered prefill to within `3.5%` to `4.5%` of `bfloat16` (`0.109` vs `0.105 s` at `B=64`, `0.544` vs `0.521 s` on `long_b16_p1024`).

The cross-GPU gap led us to suspect INT4 unpacking. In v2 of `_w4a16_gemm_kernel`, converting unpacked nibbles via `.to(tl.float32).to(a.dtype)` emitted `I2F` and `F2F` instructions. Effective weight bandwidth was near `423.4 GB/s` raw INT4 (`436.6 GB/s` including `bfloat16` scales) on `gate_up_proj` (`0.053` vs `0.077 ms`, `1.44x`) and `275.2 GB/s` raw INT4 on `down_proj` (`0.041` vs `0.061 ms`, `1.50x`). That ceiling comfortably beats L4's `300 GB/s` memory bus (`2.16x` e2e), but sits `4.8x` below A100-80GB's `2039 GB/s` HBM2e. Narrow projections (`qkv_proj` `0.72x`, `o_proj` `0.61x`) and `B=64` decode (`9.74` vs `6.70 ms` TPOT, `5914.9` vs `8225.6 tok/s`, `0.72x`) fell behind cuBLAS `bfloat16`. Likewise, `int8` KV decode at `B=16`, `ctx=2048` accelerated L4 `1.41x` (`0.187` to `0.133 ms`) but slowed A100-80GB from `0.100` to `0.122 ms`, making 8-bit KV a `48.4%` capacity win rather than a latency win on A100.

The v3 kernel in [w4a16_ops.py](../src/minserve/kernels/w4a16_ops.py) replaces `I2F`/`F2F` with bit-exact magic-constant unpacking. An initial `0x4300` `bfloat16` attempt that deferred `- 136.0 * tl.sum(a, axis=1)` inside the K-loop regressed L4 `B=1` by `28%` (`85.3` to `61.5 tok/s`) because per-tile cross-warp reductions broke pipelining. Replacing it with `((q_u4 << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0` followed by `(bits >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)` yields bit-exact `[-8, +7]` weights with zero `I2F`, zero inner-loop `F2F`, zero `tl.sum`, `56` registers, and zero spills (`0x6400` minus `1032.0` handles native `float16`). Pairing that with `(BM, 64, 64)` tiles and `4 MiB` L2-bounded Split-K lifted L4 in [l4_m7_quant.json](../results/l4_m7_quant.json) (`180/180` checks) from `85.3` to `97.5 tok/s` e2e with BF16 KV (`100.3 tok/s` pure decode, `9.97 ms` TPOT, `2.47x` vs `bfloat16`, `2.06x` past L4's `48.6 tok/s` ceiling), `B=32` to `2184.4 tok/s` (`2.08x`), and `long_b16_p1024` to `530.7 tok/s` (`1.46x`), with 8-bit KV now beating `bfloat16` KV end-to-end from `B=4` onward.

On NVIDIA A100-80GB ([a100_m7_quant.json](../results/a100_m7_quant.json), `144/144` checks, `max_kv_ulp_diff=0`), v3 flipped narrow projections past `bfloat16` (`qkv_proj` `0.72x` to `1.24x` at `M=1`, `o_proj` `0.61x` to `1.06x`), lifting `B=1` from `176.9` to `200.9 tok/s` e2e with BF16 KV (`214.1 tok/s` pure decode, `4.67 ms` TPOT, `1.18x` vs `bfloat16`, `120.7%` of `vLLM 0.35.0` at `166.4 tok/s`). Throughput beat `bfloat16` across `B=1` through `B=16` (`1.07x` to `1.18x`) and matched at `B=32` (`0.99x`) and `long_b16_p1024` (`1.00x`). Critically, removing all `32` `I2F` and `32` inner-loop `F2F` instructions falsified our conversion-pipe hypothesis: `gate_up_proj` at `M=1` stayed flat (`0.053` vs `0.054 ms`, `415.4 GB/s` raw INT4), and `down_proj` stayed near `0.042 ms` (`268.5 GB/s`). The 36 `st.shared::cta.b16` stores, `bar.sync`, and `ldmatrix` loads make layout conversion a plausible bottleneck. Confirming it requires Nsight Compute and SASS profiling.

At `B=1`, switching KV precision gave `97.0 tok/s` with FP8 on L4 and `199.3 tok/s` with INT8 on A100.

On A100, isolated L2-flushed `M=1` linear timings across 36 layers sum to `4.719 ms`, more than the integrated `4.670 ms` TPOT. The Amdahl estimates of `297` and `441 tok/s` are illustrative until an integrated trace measures each operator's share of decode time.

## What is missing and what I would build next

These results come from a single-GPU prototype with clear holes left to fill:

- Piecewise CUDA Graphs for mixed and prefill steps remain unimplemented. They explain the remaining `0.04 s` (`7.6%`) `Prefix32` gap to `vLLM` on A100-80GB (`0.525 s` compared with `0.485 s`).
- `top_p` without `top_k` still sorts all `151,936` logits inside `logits_to_probs`. Stochastic speculative decoding needs a GPU Gumbel sampler or default `top_k` cap to avoid that sort.
- Profile the A100 `gate_up_proj` kernel at `M=1` to test the layout-conversion hypothesis. Compare Marlin-style pre-shuffled MMA layouts against the measured `415 GB/s` baseline.
- Add AWQ or GPTQ scale loading for production 4-bit quality.
