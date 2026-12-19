from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from tokenizers import Tokenizer

from minserve.cudagraph import CUDAGraphRunner
from minserve.kernels.paged_ops import TRITON_AVAILABLE, check_fp8_triton_support
from minserve.kv_cache import PagedKVCache
from minserve.model import PagedBatchMetadata, QwenForCausalLM
from minserve.sampler import SamplingParams, logits_to_probs, sample_next_token


@dataclass(frozen=True)
class SpeculativeMetrics:
    prompt_tokens: int
    completion_tokens: int
    prefill_time_s: float
    decode_time_s: float
    draft_time_s: float
    verify_time_s: float
    num_rounds: int
    total_draft_tokens: int
    total_accepted_tokens: int

    @property
    def acceptance_rate(self) -> float:
        return (
            self.total_accepted_tokens / self.total_draft_tokens
            if self.total_draft_tokens > 0
            else 0.0
        )

    @property
    def mean_tokens_per_round(self) -> float:
        decode_tokens = max(self.completion_tokens - 1, 0)
        return decode_tokens / self.num_rounds if self.num_rounds > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        decode_tokens = max(self.completion_tokens - 1, 0)
        return decode_tokens / self.decode_time_s if self.decode_time_s > 0 else 0.0

    @property
    def tpot_ms(self) -> float:
        return 1e3 / self.decode_tok_s if self.decode_tok_s > 0 else 0.0


@dataclass(frozen=True)
class SpeculativeOutput:
    prompt_ids: list[int]
    output_ids: list[int]
    metrics: SpeculativeMetrics
    text: str | None = None


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def verify_draft_tokens(
    draft_tokens: list[int],
    draft_probs: torch.Tensor | None,
    target_logits: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Verify K draft tokens against target_logits of shape (K + 1, V).

    Returns (emitted_tokens, num_accepted_draft_tokens). Under stochastic sampling,
    rejection sampling against max(0, p - q) preserves the exact target distribution.
    """
    num_draft = len(draft_tokens)
    if target_logits.shape[0] != num_draft + 1:
        raise ValueError(
            f"Expected target_logits shape ({num_draft + 1}, V), got {tuple(target_logits.shape)}"
        )
    if draft_probs is not None:
        if draft_probs.shape[0] != num_draft:
            raise ValueError(
                f"Expected draft_probs length {num_draft}, got {draft_probs.shape[0]}"
            )
        if draft_probs.shape[1] != target_logits.shape[1]:
            raise ValueError(
                f"Draft vocab_size ({draft_probs.shape[1]}) != "
                f"target vocab_size ({target_logits.shape[1]})"
            )

    if params.temperature <= 0.0:
        target_ids = torch.argmax(target_logits, dim=-1).tolist()
        for j in range(num_draft):
            if target_ids[j] != draft_tokens[j]:
                return draft_tokens[:j] + [int(target_ids[j])], j
        return list(draft_tokens) + [int(target_ids[num_draft])], num_draft

    target_probs = logits_to_probs(target_logits, params)
    gen_device = generator.device if generator is not None else None

    for j in range(num_draft):
        tok = draft_tokens[j]
        p_j = target_probs[j]
        p_tok = float(p_j[tok].item())

        if draft_probs is not None:
            q_j = draft_probs[j]
            q_tok = float(q_j[tok].item())
        else:
            q_j = None
            q_tok = 1.0

        if q_tok <= 0.0:
            accept_prob = 1.0 if p_tok > 0.0 else 0.0
        else:
            accept_prob = min(1.0, p_tok / q_tok)

        u = float(
            torch.rand((), device=gen_device or torch.device("cpu"), generator=generator).item()
        )
        if u >= accept_prob:
            if q_j is not None:
                residual = torch.clamp(p_j - q_j, min=0.0)
            else:
                residual = p_j.clone()
                residual[tok] = 0.0
            res_sum = float(residual.sum().item())
            dist = (residual / res_sum) if res_sum > 0.0 else p_j
            if gen_device is not None and dist.device != gen_device:
                dist = dist.to(gen_device)
            new_tok = int(torch.multinomial(dist, num_samples=1, generator=generator).item())
            return draft_tokens[:j] + [new_tok], j

    bonus_dist = target_probs[num_draft]
    if gen_device is not None and bonus_dist.device != gen_device:
        bonus_dist = bonus_dist.to(gen_device)
    bonus_tok = int(torch.multinomial(bonus_dist, num_samples=1, generator=generator).item())
    return list(draft_tokens) + [bonus_tok], num_draft


class _SingleSeqPagedRunner:
    """Single-sequence PagedKVCache runner with optional B=1 CUDA Graph acceleration."""

    def __init__(
        self,
        model: QwenForCausalLM,
        max_seq_len: int,
        block_size: int = 16,
        use_triton: bool = True,
        use_cudagraph: bool = True,
        kv_cache_dtype: str = "auto",
    ) -> None:
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        if (
            use_triton
            and TRITON_AVAILABLE
            and self.device.type == "cuda"
            and kv_cache_dtype == "fp8"
        ):
            check_fp8_triton_support(self.device)
        self.max_seq_len = max_seq_len
        self.model.model.rotary_emb.ensure_cache(max_seq_len)
        self.block_size = block_size
        self.use_triton = use_triton

        self.num_blocks = math.ceil(max_seq_len / block_size)
        self.kv_cache = PagedKVCache.from_config(
            model.config,
            num_blocks=self.num_blocks,
            block_size=block_size,
            dtype=self.dtype,
            device=self.device,
            kv_cache_dtype=kv_cache_dtype,
        )
        self.block_table: tuple[int, ...] = tuple(range(self.num_blocks))
        self._decode_bt_full = torch.tensor(
            [list(self.block_table)], dtype=torch.int32, device=self.device
        )

        self.graph_runner: CUDAGraphRunner | None = None
        if use_cudagraph and self.device.type == "cuda":
            self.graph_runner = CUDAGraphRunner(
                model=self.model,
                kv_cache=self.kv_cache,
                max_model_len=max_seq_len,
                batch_sizes=(1,),
                use_triton=use_triton,
            )
            self.graph_runner.capture()

        self.kv_len: int = 0

    def reset(self) -> None:
        self.kv_len = 0

    def rewind(self, new_kv_len: int) -> None:
        self.kv_len = min(self.kv_len, new_kv_len)

    @torch.inference_mode()
    def forward_tokens(
        self,
        token_ids: list[int],
        start_pos: int,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        n = len(token_ids)
        if n < 1:
            raise ValueError("token_ids must be non-empty")
        end_pos = start_pos + n
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence position {end_pos} exceeds max_seq_len={self.max_seq_len}"
            )

        inp = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        pos = torch.arange(start_pos, end_pos, dtype=torch.long, device=self.device)
        slot = torch.arange(start_pos, end_pos, dtype=torch.int32, device=self.device)
        num_blks = math.ceil(end_pos / self.block_size)

        if n == 1 and self.graph_runner is not None:
            ctx = torch.tensor([end_pos], dtype=torch.int32, device=self.device)
            logits = self.graph_runner.replay(
                input_ids=inp,
                position_ids=pos,
                slot_mapping=slot,
                block_tables=self._decode_bt_full[:, :num_blks],
                context_lens=ctx,
            )
            self.kv_len = end_pos
            return logits

        if n == 1:
            ctx = torch.tensor([end_pos], dtype=torch.int32, device=self.device)
            meta = PagedBatchMetadata(
                slot_mapping=slot,
                num_decode_seqs=1,
                decode_block_tables=self._decode_bt_full[:, :num_blks],
                decode_context_lens=ctx,
                prefill_query_lens=(),
                prefill_start_positions=(),
                prefill_block_tables=(),
                sample_indices=(0,),
                use_triton=self.use_triton,
                sample_all_tokens=True,
            )
        else:
            bt_slice = self.block_table[:num_blks]
            meta = PagedBatchMetadata(
                slot_mapping=slot,
                num_decode_seqs=0,
                decode_block_tables=None,
                decode_context_lens=None,
                prefill_query_lens=(n,),
                prefill_start_positions=(start_pos,),
                prefill_block_tables=(bt_slice,),
                sample_indices=(n - 1,),
                use_triton=self.use_triton,
                sample_all_tokens=return_all_logits,
                prefill_q_starts=torch.tensor([0, n], dtype=torch.int32, device=self.device),
                prefill_kv_lens=torch.tensor([end_pos], dtype=torch.int32, device=self.device),
                prefill_start_pos_tensor=torch.tensor(
                    [start_pos], dtype=torch.int32, device=self.device
                ),
                prefill_block_tables_tensor=self._decode_bt_full[:, :num_blks],
                prefill_max_q_len=n,
                sample_indices_tensor=(
                    None
                    if return_all_logits
                    else torch.tensor([n - 1], dtype=torch.long, device=self.device)
                ),
            )

        logits = self.model.forward_paged(
            input_ids=inp,
            position_ids=pos,
            kv_cache=self.kv_cache,
            meta=meta,
        )
        self.kv_len = end_pos
        return logits


class DraftProposer(Protocol):
    def reset(self) -> None: ...

    def rewind(self, new_kv_len: int) -> None: ...

    def propose(
        self,
        tokens: list[int],
        num_draft: int,
        params: SamplingParams,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor | None]: ...


class NeuralDraftProposer:
    """Draft proposer backed by a smaller autoregressive model and CUDA-Graphed B=1 steps."""

    def __init__(
        self,
        draft_model: QwenForCausalLM,
        max_seq_len: int = 2048,
        block_size: int = 16,
        use_triton: bool = True,
        use_cudagraph: bool = True,
        kv_cache_dtype: str = "auto",
    ) -> None:
        self.runner = _SingleSeqPagedRunner(
            model=draft_model,
            max_seq_len=max_seq_len,
            block_size=block_size,
            use_triton=use_triton,
            use_cudagraph=use_cudagraph,
            kv_cache_dtype=kv_cache_dtype,
        )

    def reset(self) -> None:
        self.runner.reset()

    def rewind(self, new_kv_len: int) -> None:
        self.runner.rewind(new_kv_len)

    def _sample_and_record(
        self,
        logits: torch.Tensor,
        params: SamplingParams,
        generator: torch.Generator | None,
        probs_list: list[torch.Tensor],
    ) -> int:
        if params.temperature <= 0.0:
            return int(torch.argmax(logits[0], dim=-1).item())
        probs = logits_to_probs(logits, params)
        probs_list.append(probs)
        sample_probs = (
            probs.to(generator.device)
            if generator is not None and probs.device != generator.device
            else probs
        )
        return int(torch.multinomial(sample_probs, num_samples=1, generator=generator).item())

    @torch.inference_mode()
    def propose(
        self,
        tokens: list[int],
        num_draft: int,
        params: SamplingParams,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor | None]:
        if num_draft <= 0 or len(tokens) >= self.runner.max_seq_len:
            return [], None

        unfed = tokens[self.runner.kv_len :]
        assert unfed, "Expected at least one unfed token for draft proposer"
        logits = self.runner.forward_tokens(
            unfed, start_pos=self.runner.kv_len, return_all_logits=False
        )

        draft_tokens: list[int] = []
        probs_list: list[torch.Tensor] = []

        tok = self._sample_and_record(logits, params, generator, probs_list)
        draft_tokens.append(tok)

        for _ in range(num_draft - 1):
            if self.runner.kv_len >= self.runner.max_seq_len:
                break
            logits = self.runner.forward_tokens(
                [tok], start_pos=self.runner.kv_len, return_all_logits=False
            )
            tok = self._sample_and_record(logits, params, generator, probs_list)
            draft_tokens.append(tok)

        draft_probs = torch.cat(probs_list, dim=0) if probs_list else None
        return draft_tokens, draft_probs


class NgramDraftProposer:
    """Zero-VRAM prompt-lookup n-gram drafter (ideal for coding & RAG copy patterns)."""

    def __init__(self, ngram_size: int = 3) -> None:
        if ngram_size < 1:
            raise ValueError("ngram_size must be >= 1")
        self.ngram_size = ngram_size

    def reset(self) -> None:
        return None

    def rewind(self, new_kv_len: int) -> None:
        return None

    def propose(
        self,
        tokens: list[int],
        num_draft: int,
        params: SamplingParams,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor | None]:
        if num_draft <= 0 or len(tokens) < self.ngram_size + 1:
            return [], None

        n = self.ngram_size
        needle = tokens[-n:]
        for i in range(len(tokens) - n - 1, -1, -1):
            if tokens[i : i + n] == needle:
                end = min(i + n + num_draft, len(tokens))
                return list(tokens[i + n : end]), None
        return [], None


class SpeculativeEngine:
    """Single-stream speculative decoding engine with exact rejection sampling."""

    def __init__(
        self,
        target_model: QwenForCausalLM,
        proposer: DraftProposer,
        num_speculative_tokens: int = 4,
        max_seq_len: int = 2048,
        block_size: int = 16,
        use_triton: bool = True,
        use_cudagraph: bool = True,
        tokenizer: Tokenizer | None = None,
        kv_cache_dtype: str = "auto",
    ) -> None:
        if num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens must be >= 1")
        self.target = _SingleSeqPagedRunner(
            model=target_model,
            max_seq_len=max_seq_len,
            block_size=block_size,
            use_triton=use_triton,
            use_cudagraph=use_cudagraph,
            kv_cache_dtype=kv_cache_dtype,
        )
        self.proposer = proposer
        self.num_speculative_tokens = num_speculative_tokens
        self.tokenizer = tokenizer
        self.device = self.target.device

    @classmethod
    def from_pretrained(
        cls,
        target_model_id_or_dir: str | Path,
        draft_model_id_or_dir: str | Path | None = None,
        num_speculative_tokens: int = 4,
        max_seq_len: int = 2048,
        block_size: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        use_triton: bool = True,
        use_cudagraph: bool = True,
        ngram_size: int = 3,
        quantize: str | None = None,
        w4a16_group_size: int = 128,
        kv_cache_dtype: str = "auto",
    ) -> SpeculativeEngine:
        if quantize not in (None, "w4a16"):
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None or 'w4a16'")
        dev = torch.device(device)
        if use_triton and TRITON_AVAILABLE and dev.type == "cuda" and kv_cache_dtype == "fp8":
            check_fp8_triton_support(dev)
        local_target = Path(target_model_id_or_dir)
        if local_target.is_dir():
            target_dir = local_target
        else:
            from huggingface_hub import snapshot_download

            target_dir = Path(
                snapshot_download(
                    repo_id=str(target_model_id_or_dir),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )
        target_model = QwenForCausalLM.from_pretrained(
            target_dir,
            dtype=dtype,
            device=device,
            quantize=quantize,
            w4a16_group_size=w4a16_group_size,
        )
        tok_path = target_dir / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None

        proposer: DraftProposer
        if draft_model_id_or_dir is not None:
            draft_model = QwenForCausalLM.from_pretrained(
                draft_model_id_or_dir,
                dtype=dtype,
                device=device,
                quantize=quantize,
                w4a16_group_size=w4a16_group_size,
            )
            proposer = NeuralDraftProposer(
                draft_model=draft_model,
                max_seq_len=max_seq_len,
                block_size=block_size,
                use_triton=use_triton,
                use_cudagraph=use_cudagraph,
                kv_cache_dtype=kv_cache_dtype,
            )
        else:
            proposer = NgramDraftProposer(ngram_size=ngram_size)

        return cls(
            target_model=target_model,
            proposer=proposer,
            num_speculative_tokens=num_speculative_tokens,
            max_seq_len=max_seq_len,
            block_size=block_size,
            use_triton=use_triton,
            use_cudagraph=use_cudagraph,
            tokenizer=tokenizer,
            kv_cache_dtype=kv_cache_dtype,
        )

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        generator: torch.Generator | None = None,
    ) -> SpeculativeOutput:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        params = params or SamplingParams()
        if len(prompt_ids) >= self.target.max_seq_len:
            raise ValueError(
                f"Prompt length {len(prompt_ids)} >= max_seq_len={self.target.max_seq_len}"
            )

        self.target.reset()
        self.proposer.reset()

        stop_ids = set() if params.ignore_eos else set(params.stop_token_ids)
        if not params.ignore_eos and self.target.model.config.eos_token_id is not None:
            stop_ids.add(self.target.model.config.eos_token_id)

        # Prefill target model
        _sync_device(self.device)
        t_prefill_start = time.perf_counter()
        prefill_logits = self.target.forward_tokens(
            prompt_ids, start_pos=0, return_all_logits=False
        )
        first_tok_tensor = sample_next_token(
            prefill_logits
            if generator is None or prefill_logits.device == generator.device
            else prefill_logits.to(generator.device),
            params,
            generator=generator,
        )
        first_tok = int(first_tok_tensor.item())
        _sync_device(self.device)
        prefill_time_s = time.perf_counter() - t_prefill_start

        generated: list[int] = [first_tok]
        tokens: list[int] = list(prompt_ids) + [first_tok]

        draft_time_s = 0.0
        verify_time_s = 0.0
        num_rounds = 0
        total_draft = 0
        total_accepted = 0

        _sync_device(self.device)
        t_decode_start = time.perf_counter()

        while (
            len(generated) < params.max_new_tokens
            and generated[-1] not in stop_ids
            and len(tokens) < self.target.max_seq_len
        ):
            remaining_budget = min(
                params.max_new_tokens - len(generated),
                self.target.max_seq_len - len(tokens),
            )
            k = min(self.num_speculative_tokens, max(remaining_budget - 1, 0))

            _sync_device(self.device)
            t_d = time.perf_counter()
            draft_tokens, draft_probs = self.proposer.propose(
                tokens, num_draft=k, params=params, generator=generator
            )
            _sync_device(self.device)
            draft_time_s += time.perf_counter() - t_d

            k_actual = len(draft_tokens)
            start_pos = len(tokens) - 1
            assert self.target.kv_len == start_pos
            verify_ids = [tokens[-1]] + draft_tokens

            _sync_device(self.device)
            t_v = time.perf_counter()
            target_logits = self.target.forward_tokens(
                verify_ids, start_pos=start_pos, return_all_logits=True
            )
            emitted, num_accepted = verify_draft_tokens(
                draft_tokens, draft_probs, target_logits, params, generator=generator
            )
            _sync_device(self.device)
            verify_time_s += time.perf_counter() - t_v

            trimmed: list[int] = []
            for tok_id in emitted:
                trimmed.append(tok_id)
                if (
                    tok_id in stop_ids
                    or len(generated) + len(trimmed) >= params.max_new_tokens
                    or len(tokens) + len(trimmed) >= self.target.max_seq_len
                ):
                    break

            generated.extend(trimmed)
            tokens.extend(trimmed)

            new_kv_len = len(tokens) - 1
            self.target.rewind(new_kv_len)
            self.proposer.rewind(new_kv_len)

            num_rounds += 1
            total_draft += k_actual
            total_accepted += min(num_accepted, len(trimmed))

        _sync_device(self.device)
        decode_time_s = time.perf_counter() - t_decode_start

        text = self.tokenizer.decode(generated) if self.tokenizer is not None else None
        metrics = SpeculativeMetrics(
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            prefill_time_s=prefill_time_s,
            decode_time_s=decode_time_s,
            draft_time_s=draft_time_s,
            verify_time_s=verify_time_s,
            num_rounds=num_rounds,
            total_draft_tokens=total_draft,
            total_accepted_tokens=total_accepted,
        )
        return SpeculativeOutput(
            prompt_ids=list(prompt_ids),
            output_ids=generated,
            metrics=metrics,
            text=text,
        )

    def generate(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        generator: torch.Generator | None = None,
    ) -> SpeculativeOutput:
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded; call generate_ids() or load tokenizer.json.")
        prompt_ids = self.tokenizer.encode(prompt).ids
        return self.generate_ids(prompt_ids, params=params, generator=generator)
