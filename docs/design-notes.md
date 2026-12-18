# Designing minserve for CPU-first verification and single-GPU profiling

`minserve` separates correctness verification from GPU performance profiling. Every scheduler transition, Radix block invariant, CUDA Graph padding path, and Triton kernel has a pure-PyTorch reference path that runs on CPU.

The local environment installs a 212 MB CPU-only PyTorch wheel and runs `31` unit, parity, and statistical tests against HuggingFace `transformers` on a 2-layer tiny config in 11 seconds. Remote NVIDIA L4 GPU sessions run only for Triton compilation, CUDA Graph capture, and real-weight benchmarks on `Qwen/Qwen2.5-3B-Instruct`.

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

To compare against `vLLM` on the same L4 without dependency conflicts, [bench_vllm_comparison.py](../benchmarks/bench_vllm_comparison.py) writes one deterministic token-ID workload file, runs `minserve` and `vLLM 0.35.0` in isolated processes and virtual environments, and merges both JSON outputs.

In [l4_vllm_comparison.json](../results/l4_vllm_comparison.json) (`64`-token prompts, `128` output tokens, greedy decoding with `ignore_eos=True`), `minserve` with CUDA Graphs reaches `94.5%` of `vLLM` at `B=1` (`36.9` compared with `39.1 tok/s`), `93.6%` at `B=4` (`141.3` compared with `151.0 tok/s`), `92.6%` at `B=8` (`274.7` compared with `296.7 tok/s`), `90.0%` at `B=16` (`515.3` compared with `572.4 tok/s`), and `86.0%` at `B=32` (`876.8` compared with `1019.2 tok/s`). On the 32-request shared-prefix burst (`256`-token warm prefix, `24` to `48` fresh suffix tokens, `64` output tokens), `minserve` hits `730.8 tok/s` (`88.2%` prefix hit rate) compared with `1000.6 tok/s` for `vLLM` (`73.0%`).

The widening gap from `5.5%` at `B=1` to `14.0%` at `B=32` and `27.0%` on the shared-prefix burst points directly to the layers `minserve` leaves unfused:

- At `B=1` through `B=16`, decode is dominated by streaming `6.17 GB` of `bfloat16` weights out of L4 HBM, so our CUDA Graph runner and two Triton kernels stay within `6%` to `10%` of `vLLM`.
- By `B=32`, activation traffic and launch latency across unfused `RMSNorm`, residual addition, `SwiGLU`, and separate QKV projections start to matter, while `vLLM` runs fused native `fused_add_rms_norm`, fused QKV and gate-up projections, and FlashInfer attention.
- During the 32-request shared-prefix burst, `minserve` exits CUDA Graphs back to eager Python on every chunked-prefill step and only replays graphs during pure decode (`63` replays), while `vLLM` uses piecewise CUDA Graphs and fused variable-length attention across mixed batches.

On greedy token parity over the first 32 output tokens, `minserve` and `vLLM` matched identically at `B=8` and `B=16` and drifted at `B=1`, `B=4`, and `B=32`. Uniformly random synthetic token IDs produce flat logit distributions where a one-ULP `bfloat16` reduction order difference between separate and fused projections flips argmax ties early.

## What is missing and what I would build next

These results come from a single-GPU prototype with clear holes left to fill:

- All benchmarks so far target a single NVIDIA L4 (`300 GB/s`). Running [bench_vllm_comparison.py](../benchmarks/bench_vllm_comparison.py) on an `A100` (`1555` to `2039 GB/s`, ridge point `153.0` to `200.6 FLOPs/byte`) will test how much wider the gap to `vLLM` opens when HBM bandwidth increases `5x` to `6.8x` and exposes unfused ops sooner.
- Stochastic speculative decoding needs top-k pre-filtering or a GPU Gumbel sampler so `logits_to_probs` stops sorting `151,936` logits per draft step.
- Single-request decode sits at `76.9%` of L4 HBM bandwidth because `RMSNorm`, `SwiGLU`, and residual additions still run as separate PyTorch kernels, and `paged_decode_attention` does not split long contexts across SMs.
- Weight and KV quantization (`W4A16` or FP8 KV) are modeled in `roofline.py` (`3.5x` theoretical decode speedup at `B=1`) but not implemented in the Triton kernels or weight loader.
