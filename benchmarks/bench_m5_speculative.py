from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from minserve.config import ModelConfig
from minserve.engine import PagedEngine
from minserve.model import QwenForCausalLM
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig
from minserve.speculative import NeuralDraftProposer, NgramDraftProposer, SpeculativeEngine


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_tasks(tokenizer: Tokenizer | None, vocab_size: int) -> dict[str, list[int]]:
    if tokenizer is None:
        # Synthetic task patterns for local CPU testing
        code_pat = [40, 41, 42, 43, 44, 45, 46, 47]
        rag_fact = [80, 81, 82, 83, 84, 85, 86, 87, 88, 89]
        return {
            "coding": code_pat * 6 + [50, 51, 52],
            "rag": rag_fact * 4 + [90, 91] + rag_fact[:4],
            "chat": [16 + (i * 13) % (vocab_size - 32) for i in range(48)],
        }

    def _chatml(user_text: str) -> list[int]:
        prompt = (
            "<|im_start|>system\nYou are a concise ML systems assistant.<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return tokenizer.encode(prompt).ids

    rag_ctx = (
        "Technical Brief on LLM Serving Primitives:\n"
        "1. PagedAttention partitions each request's KV cache into fixed-size physical blocks of "
        "16 tokens, mapping logical positions through a per-sequence block table. This eliminates "
        "external fragmentation and bounds internal waste to at most 15 tokens per sequence.\n"
        "2. RadixAttention organizes completed KV blocks in a prefix tree indexed by token "
        "chunks. Shared system prompts stay pinned via reference counting and evict leaf-first "
        "under an LRU policy when free blocks run low.\n"
        "3. FlashDecoding splits long KV contexts across thread blocks using online softmax "
        "rescaling so single-query decode saturates HBM bandwidth across all SMs.\n\n"
        "Question: Summarize PagedAttention, RadixAttention, and FlashDecoding from the brief "
        "above in three short bullet points, preserving the exact technical terms and numbers."
    )
    return {
        "coding": _chatml(
            "Write a clean Python LRUCache class using collections.OrderedDict with get, put, "
            "type annotations, and a brief docstring. Output only code."
        ),
        "rag": _chatml(rag_ctx),
        "chat": _chatml(
            "Explain why single-request LLM decoding is memory-bandwidth bound and how "
            "continuous batching shifts execution toward the compute roofline."
        ),
    }


def _run_paged_baseline(
    engine: PagedEngine,
    prompt_ids: list[int],
    params: SamplingParams,
) -> dict:
    engine.block_manager.prefix_cache_hits_tokens = 0
    engine.block_manager.prefix_cache_queries_tokens = 0
    seq = engine.add_request(prompt_ids, params)

    _sync(engine.device)
    t_pre = time.perf_counter()
    engine.step()  # Prefill + first token
    _sync(engine.device)
    prefill_s = time.perf_counter() - t_pre

    _sync(engine.device)
    t_dec = time.perf_counter()
    while engine.has_unfinished_requests():
        engine.step()
    _sync(engine.device)
    decode_s = time.perf_counter() - t_dec

    decode_tokens = max(len(seq.output_ids) - 1, 0)
    decode_tok_s = decode_tokens / decode_s if decode_s > 0 else 0.0
    return {
        "output_ids": list(seq.output_ids),
        "completion_tokens": len(seq.output_ids),
        "prefill_time_s": prefill_s,
        "decode_time_s": decode_s,
        "decode_tok_s": decode_tok_s,
        "tpot_ms": (1e3 / decode_tok_s) if decode_tok_s > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 5: Speculative decoding (0.5B->3B & N-gram) across coding/RAG/chat."
    )
    parser.add_argument("--target-model", default=None, help="Target HF repo ID or dir")
    parser.add_argument("--draft-model", default=None, help="Draft HF repo ID or dir")
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--ngram-size", type=int, default=3)
    parser.add_argument("--ngram-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    tokenizer: Tokenizer | None = None

    if args.target_model is None:
        torch.manual_seed(0)
        t_cfg = ModelConfig.tiny(qwen3=False)
        t_cfg = ModelConfig(**{**t_cfg.__dict__, "eos_token_id": None})
        d_cfg = ModelConfig(**{**t_cfg.__dict__, "num_hidden_layers": 1})
        dtype = torch.float32
        target_model = QwenForCausalLM(t_cfg).to(device=device, dtype=dtype).eval()
        torch.manual_seed(1)
        draft_model = QwenForCausalLM(d_cfg).to(device=device, dtype=dtype).eval()
        target_label = "tiny-2L-cpu"
        draft_label = "tiny-1L-cpu"
    else:
        from huggingface_hub import snapshot_download

        dtype = getattr(torch, args.dtype)
        local_t = Path(args.target_model)
        t_dir = (
            local_t
            if local_t.is_dir()
            else Path(
                snapshot_download(
                    repo_id=args.target_model,
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )
        )
        target_model = QwenForCausalLM.from_pretrained(t_dir, dtype=dtype, device=device)
        tok_path = t_dir / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        draft_id = args.draft_model or "Qwen/Qwen2.5-0.5B-Instruct"
        draft_model = QwenForCausalLM.from_pretrained(draft_id, dtype=dtype, device=device)
        target_label = args.target_model
        draft_label = draft_id

    num_blocks = (args.max_seq_len + args.block_size - 1) // args.block_size
    tasks = _build_tasks(tokenizer, target_model.config.vocab_size)

    eager_engine = PagedEngine(
        target_model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=1,
            max_num_batched_tokens=args.max_seq_len,
            max_model_len=args.max_seq_len,
            block_size=args.block_size,
            num_blocks=num_blocks,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=False,
        ),
    )
    graph_engine = PagedEngine(
        target_model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=1,
            max_num_batched_tokens=args.max_seq_len,
            max_model_len=args.max_seq_len,
            block_size=args.block_size,
            num_blocks=num_blocks,
            enable_prefix_caching=False,
            use_triton=True,
            use_cudagraph=True,
            cudagraph_batch_sizes=(1,),
        ),
    )

    neural_proposer = NeuralDraftProposer(
        draft_model=draft_model,
        max_seq_len=args.max_seq_len,
        block_size=args.block_size,
        use_triton=True,
        use_cudagraph=True,
    )
    ngram_proposer = NgramDraftProposer(ngram_size=args.ngram_size)
    spec_engine = SpeculativeEngine(
        target_model=target_model,
        proposer=neural_proposer,
        num_speculative_tokens=args.k_values[0],
        max_seq_len=args.max_seq_len,
        block_size=args.block_size,
        use_triton=True,
        use_cudagraph=True,
        tokenizer=tokenizer,
    )

    # Warmup all runners before timing
    warm_prompt = tasks["coding"][:24]
    warm_params = SamplingParams(max_new_tokens=12, temperature=0.0)
    _ = _run_paged_baseline(eager_engine, warm_prompt, warm_params)
    _ = _run_paged_baseline(graph_engine, warm_prompt, warm_params)
    _ = spec_engine.generate_ids(warm_prompt, warm_params)
    spec_engine.proposer = ngram_proposer
    _ = spec_engine.generate_ids(warm_prompt, warm_params)
    spec_engine.proposer = neural_proposer

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Target: {target_label} | Draft: {draft_label} | Device: {dev_name} ({dtype})")
    draft_cap = bool(
        neural_proposer.runner.graph_runner and neural_proposer.runner.graph_runner.is_captured
    )
    target_cap = bool(
        spec_engine.target.graph_runner and spec_engine.target.graph_runner.is_captured
    )
    print(
        f"Max new tokens: {args.max_new_tokens} | "
        f"Draft graph captured: {draft_cap} | "
        f"Target graph captured: {target_cap}\n"
    )

    greedy_params = SamplingParams(max_new_tokens=args.max_new_tokens, temperature=0.0)
    stoch_params = SamplingParams(
        max_new_tokens=args.max_new_tokens, temperature=0.7, top_p=0.95
    )
    gen = torch.Generator().manual_seed(42)

    all_results: dict[str, dict] = {}
    method_agg: dict[str, list[dict]] = {}

    header = (
        f"{'Method':<24} | {'Tok/s':>6} | {'vs Eager':>8} | {'vs Graph':>8} | "
        f"{'Alpha':>6} | {'Tok/Rnd':>7} | {'Draft ms':>8} | {'Verif ms':>8} | {'Parity'}"
    )

    for task_name, prompt_ids in tasks.items():
        print(f"=== Task: {task_name} (prompt={len(prompt_ids)} tokens) ===")
        print(header)
        print("-" * len(header))

        eager_res = _run_paged_baseline(eager_engine, prompt_ids, greedy_params)
        graph_res = _run_paged_baseline(graph_engine, prompt_ids, greedy_params)
        ref_ids = graph_res["output_ids"]

        task_dict: dict[str, dict] = {
            "baseline_eager": {k: v for k, v in eager_res.items() if k != "output_ids"},
            "baseline_cudagraph": {k: v for k, v in graph_res.items() if k != "output_ids"},
        }

        for label, r in [
            ("Target Eager (B=1)", eager_res),
            ("Target CUDAGraph (B=1)", graph_res),
        ]:
            sp_e = r["decode_tok_s"] / max(eager_res["decode_tok_s"], 1e-9)
            sp_g = r["decode_tok_s"] / max(graph_res["decode_tok_s"], 1e-9)
            print(
                f"{label:<24} | {r['decode_tok_s']:>6.1f} | {sp_e:>7.2f}x | {sp_g:>7.2f}x | "
                f"{'  n/a':>6} | {'  n/a':>7} | {'   n/a':>8} | {'   n/a':>8} | ref"
            )
            method_agg.setdefault(label, []).append(
                {"tok_s": r["decode_tok_s"], "sp_e": sp_e, "sp_g": sp_g, "alpha": None}
            )

        spec_configs: list[tuple[str, object, int, SamplingParams]] = [
            (f"Spec Neural (K={k})", neural_proposer, k, greedy_params) for k in args.k_values
        ]
        spec_configs.append(
            (
                f"Spec Ngram (n={args.ngram_size}, K={args.ngram_k})",
                ngram_proposer,
                args.ngram_k,
                greedy_params,
            )
        )
        spec_k4 = 4 if 4 in args.k_values else args.k_values[0]
        spec_configs.append(
            (f"Spec Neural T=0.7 (K={spec_k4})", neural_proposer, spec_k4, stoch_params)
        )

        for label, prop, k_val, sp_params in spec_configs:
            spec_engine.proposer = prop  # type: ignore[assignment]
            spec_engine.num_speculative_tokens = k_val
            out = spec_engine.generate_ids(
                prompt_ids,
                sp_params,
                generator=gen if sp_params.temperature > 0 else None,
            )
            m = out.metrics
            sp_e = m.decode_tok_s / max(eager_res["decode_tok_s"], 1e-9)
            sp_g = m.decode_tok_s / max(graph_res["decode_tok_s"], 1e-9)

            if sp_params.temperature <= 0.0:
                if out.output_ids == ref_ids:
                    parity_str = "exact"
                else:
                    first_diff = next(
                        (
                            idx
                            for idx, (a, b) in enumerate(
                                zip(out.output_ids, ref_ids, strict=False)
                            )
                            if a != b
                        ),
                        min(len(out.output_ids), len(ref_ids)),
                    )
                    parity_str = f"diff@{first_diff}"
            else:
                parity_str = "stoch"

            print(
                f"{label:<24} | {m.decode_tok_s:>6.1f} | {sp_e:>7.2f}x | {sp_g:>7.2f}x | "
                f"{100.0 * m.acceptance_rate:>5.1f}% | {m.mean_tokens_per_round:>7.2f} | "
                f"{m.draft_time_s * 1e3:>7.1f}m | {m.verify_time_s * 1e3:>7.1f}m | {parity_str}"
            )
            rec = {
                "completion_tokens": m.completion_tokens,
                "decode_tok_s": m.decode_tok_s,
                "tpot_ms": m.tpot_ms,
                "speedup_vs_eager": sp_e,
                "speedup_vs_cudagraph": sp_g,
                "acceptance_rate": m.acceptance_rate,
                "mean_tokens_per_round": m.mean_tokens_per_round,
                "num_rounds": m.num_rounds,
                "total_draft_tokens": m.total_draft_tokens,
                "total_accepted_tokens": m.total_accepted_tokens,
                "draft_time_ms": m.draft_time_s * 1e3,
                "verify_time_ms": m.verify_time_s * 1e3,
                "parity": parity_str,
            }
            task_dict[label] = rec
            method_agg.setdefault(label, []).append(
                {
                    "tok_s": m.decode_tok_s,
                    "sp_e": sp_e,
                    "sp_g": sp_g,
                    "alpha": m.acceptance_rate,
                }
            )

        all_results[task_name] = task_dict
        print()

    print("=== Aggregate Mean Across Tasks ===")
    agg_header = (
        f"{'Method':<24} | {'Mean Tok/s':>10} | {'vs Eager':>8} | "
        f"{'vs Graph':>8} | {'Mean Alpha':>10}"
    )
    print(agg_header)
    print("-" * len(agg_header))
    summary: dict[str, dict] = {}
    for label, rows in method_agg.items():
        mean_tok_s = sum(r["tok_s"] for r in rows) / len(rows)
        mean_sp_e = sum(r["sp_e"] for r in rows) / len(rows)
        mean_sp_g = sum(r["sp_g"] for r in rows) / len(rows)
        alphas = [r["alpha"] for r in rows if r["alpha"] is not None]
        mean_alpha = (sum(alphas) / len(alphas)) if alphas else None
        alpha_str = f"{100.0 * mean_alpha:>9.1f}%" if mean_alpha is not None else f"{'n/a':>10}"
        print(
            f"{label:<24} | {mean_tok_s:>10.1f} | {mean_sp_e:>7.2f}x | "
            f"{mean_sp_g:>7.2f}x | {alpha_str}"
        )
        summary[label] = {
            "mean_decode_tok_s": mean_tok_s,
            "mean_speedup_vs_eager": mean_sp_e,
            "mean_speedup_vs_cudagraph": mean_sp_g,
            "mean_acceptance_rate": mean_alpha,
        }

    payload = {
        "target_model": target_label,
        "draft_model": draft_label,
        "device": dev_name,
        "dtype": str(dtype),
        "max_new_tokens": args.max_new_tokens,
        "tasks": all_results,
        "aggregate": summary,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
