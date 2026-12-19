from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from minserve.block_manager import BlockManager
from minserve.cudagraph import (
    CUDAGraphRunner,
    default_graph_batch_sizes,
    select_graph_batch_size,
)
from minserve.kernels.paged_ops import TRITON_AVAILABLE, check_fp8_triton_support
from minserve.kv_cache import ContiguousKVCache, PagedKVCache, SlotKVCache
from minserve.model import BatchMetadata, PagedBatchMetadata, QwenForCausalLM
from minserve.sampler import SamplingParams, sample_batch, sample_next_token
from minserve.scheduler import PagedScheduler, PagedSchedulerConfig, Scheduler, SchedulerConfig
from minserve.sequence import Sequence


@dataclass(frozen=True)
class GenerationMetrics:
    prompt_tokens: int
    completion_tokens: int
    prefill_time_s: float
    decode_time_s: float

    @property
    def ttft_s(self) -> float:
        return self.prefill_time_s

    @property
    def tpot_s(self) -> float:
        decode_steps = max(self.completion_tokens - 1, 0)
        return self.decode_time_s / decode_steps if decode_steps > 0 else 0.0

    @property
    def prefill_tok_s(self) -> float:
        return self.prompt_tokens / self.prefill_time_s if self.prefill_time_s > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        decode_steps = max(self.completion_tokens - 1, 0)
        return decode_steps / self.decode_time_s if self.decode_time_s > 0 else 0.0


@dataclass(frozen=True)
class GenerationOutput:
    prompt_ids: list[int]
    output_ids: list[int]
    metrics: GenerationMetrics
    text: str | None = None


@dataclass(frozen=True)
class StepStats:
    step_time_s: float
    total_tokens: int
    num_decode_seqs: int
    num_prefill_seqs: int
    emitted_tokens: list[tuple[int, int]]  # (seq_id, token_id)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class MinimalEngine:
    """Milestone 1 single-request prefill + decode engine with explicit KV cache timing."""

    def __init__(
        self,
        model: QwenForCausalLM,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        quantize: str | None = None,
        w4a16_group_size: int = 128,
    ) -> MinimalEngine:
        if quantize not in (None, "w4a16"):
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None or 'w4a16'")
        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            model_dir = local_path
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(
                snapshot_download(
                    repo_id=str(model_id_or_dir),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )
        model = QwenForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            device=device,
            quantize=quantize,
            w4a16_group_size=w4a16_group_size,
        )
        tok_path = model_dir / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        return cls(model=model, tokenizer=tokenizer)

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
    ) -> GenerationOutput:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        params = params or SamplingParams()

        stop_ids = set() if params.ignore_eos else set(params.stop_token_ids)
        if not params.ignore_eos and self.model.config.eos_token_id is not None:
            stop_ids.add(self.model.config.eos_token_id)

        prompt_len = len(prompt_ids)
        max_cache_len = prompt_len + params.max_new_tokens
        kv_cache = ContiguousKVCache.from_config(
            self.model.config,
            batch_size=1,
            max_seq_len=max_cache_len,
            dtype=self.dtype,
            device=self.device,
        )

        # Prefill phase
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        _sync_device(self.device)
        t0 = time.perf_counter()
        logits = self.model(
            input_ids=input_tensor,
            kv_cache=kv_cache,
            start_pos=0,
            last_token_only=True,
        )
        kv_cache.advance(prompt_len)
        next_token = sample_next_token(logits[:, -1, :], params)
        _sync_device(self.device)
        prefill_time_s = time.perf_counter() - t0

        generated: list[int] = [int(next_token.item())]

        # Decode phase
        _sync_device(self.device)
        t_decode_start = time.perf_counter()
        for _ in range(params.max_new_tokens - 1):
            if generated[-1] in stop_ids:
                break
            logits = self.model(
                input_ids=next_token,
                kv_cache=kv_cache,
                start_pos=kv_cache.seq_len,
                last_token_only=True,
            )
            kv_cache.advance(1)
            next_token = sample_next_token(logits[:, -1, :], params)
            generated.append(int(next_token.item()))
        _sync_device(self.device)
        decode_time_s = time.perf_counter() - t_decode_start

        text = self.tokenizer.decode(generated) if self.tokenizer is not None else None
        metrics = GenerationMetrics(
            prompt_tokens=prompt_len,
            completion_tokens=len(generated),
            prefill_time_s=prefill_time_s,
            decode_time_s=decode_time_s,
        )
        return GenerationOutput(
            prompt_ids=prompt_ids,
            output_ids=generated,
            metrics=metrics,
            text=text,
        )

    def generate(self, prompt: str, params: SamplingParams | None = None) -> GenerationOutput:
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded; call generate_ids() or load tokenizer.json.")
        prompt_ids = self.tokenizer.encode(prompt).ids
        return self.generate_ids(prompt_ids, params=params)


class ContinuousEngine:
    """Milestone 2 continuous-batching + chunked-prefill serving engine."""

    def __init__(
        self,
        model: QwenForCausalLM,
        scheduler_config: SchedulerConfig | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        sched_cfg = scheduler_config or SchedulerConfig()
        self.model.model.rotary_emb.ensure_cache(sched_cfg.max_model_len)
        self.kv_cache = SlotKVCache.from_config(
            self.model.config,
            max_num_seqs=sched_cfg.max_num_seqs,
            max_seq_len=sched_cfg.max_model_len,
            dtype=self.dtype,
            device=self.device,
        )
        self.scheduler = Scheduler(sched_cfg, self.kv_cache)
        self._next_seq_id = 0
        self.step_history: list[StepStats] = []

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path,
        scheduler_config: SchedulerConfig | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        quantize: str | None = None,
        w4a16_group_size: int = 128,
    ) -> ContinuousEngine:
        if quantize not in (None, "w4a16"):
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None or 'w4a16'")
        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            model_dir = local_path
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(
                snapshot_download(
                    repo_id=str(model_id_or_dir),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )
        model = QwenForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            device=device,
            quantize=quantize,
            w4a16_group_size=w4a16_group_size,
        )
        tok_path = model_dir / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        return cls(model=model, scheduler_config=scheduler_config, tokenizer=tokenizer)

    def add_request(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        arrival_time_s: float | None = None,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            sampling_params=params or SamplingParams(),
            arrival_time_s=(
                arrival_time_s if arrival_time_s is not None else time.perf_counter()
            ),
        )
        self._next_seq_id += 1
        self.scheduler.add_sequence(seq)
        return seq

    def add_prompt(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        arrival_time_s: float | None = None,
    ) -> Sequence:
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded; call add_request() with token IDs.")
        return self.add_request(
            self.tokenizer.encode(prompt).ids,
            params=params,
            arrival_time_s=arrival_time_s,
        )

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.inference_mode()
    def step(self) -> StepStats | None:
        batch = self.scheduler.schedule()
        if batch.is_empty:
            return None

        packed_tokens: list[int] = []
        packed_positions: list[int] = []
        slot_ids: list[int] = []
        query_lens: list[int] = []
        start_positions: list[int] = []
        sample_indices: list[int] = []
        sample_seqs: list[Sequence] = []

        offset = 0
        for item in batch.items:
            seq = item.seq
            assert seq.slot_id is not None

            if item.is_prefill:
                start_pos = seq.num_prefilled_tokens
                toks = seq.prompt_ids[start_pos : start_pos + item.num_tokens]
            else:
                start_pos = seq.cached_len
                toks = [seq.output_ids[-1]]

            packed_tokens.extend(toks)
            packed_positions.extend(range(start_pos, start_pos + item.num_tokens))
            slot_ids.append(seq.slot_id)
            query_lens.append(item.num_tokens)
            start_positions.append(start_pos)

            if item.is_last_chunk:
                sample_indices.append(offset + item.num_tokens - 1)
                sample_seqs.append(seq)
            offset += item.num_tokens

        input_tensor = torch.tensor(packed_tokens, dtype=torch.long, device=self.device)
        pos_tensor = torch.tensor(packed_positions, dtype=torch.long, device=self.device)
        meta = BatchMetadata(
            slot_ids=tuple(slot_ids),
            query_lens=tuple(query_lens),
            start_positions=tuple(start_positions),
            sample_indices=tuple(sample_indices),
        )

        _sync_device(self.device)
        t0 = time.perf_counter()
        logits = self.model.forward_batch(
            input_ids=input_tensor,
            position_ids=pos_tensor,
            kv_cache=self.kv_cache,
            meta=meta,
        )

        # Advance prefill progress for all scheduled prefill chunks
        for item in batch.items:
            if item.is_prefill:
                item.seq.num_prefilled_tokens += item.num_tokens

        emitted: list[tuple[int, int]] = []
        eos_default = self.model.config.eos_token_id
        max_model_len = self.scheduler.config.max_model_len

        _sync_device(self.device)
        now = time.perf_counter()

        for row_idx, seq in enumerate(sample_seqs):
            tok_id = int(
                sample_next_token(logits[row_idx : row_idx + 1], seq.sampling_params).item()
            )
            seq.output_ids.append(tok_id)
            if seq.first_token_time_s is None:
                seq.first_token_time_s = now
            seq.token_timestamps_s.append(now)
            emitted.append((seq.seq_id, tok_id))

            stop_ids = (
                set() if seq.sampling_params.ignore_eos else set(seq.sampling_params.stop_token_ids)
            )
            if not seq.sampling_params.ignore_eos and eos_default is not None:
                stop_ids.add(eos_default)

            done = (
                tok_id in stop_ids
                or len(seq.output_ids) >= seq.sampling_params.max_new_tokens
                or seq.total_len >= max_model_len
            )
            if done:
                self.scheduler.finish_sequence(seq, finish_time_s=now)

        step_stats = StepStats(
            step_time_s=now - t0,
            total_tokens=batch.total_tokens,
            num_decode_seqs=batch.num_decode_seqs,
            num_prefill_seqs=batch.num_prefill_seqs,
            emitted_tokens=emitted,
        )
        self.step_history.append(step_stats)
        return step_stats

    def run_to_completion(self) -> list[Sequence]:
        while self.has_unfinished_requests():
            self.step()
        return list(self.scheduler.finished)


class PagedEngine:
    """Milestone 3 serving engine with PagedKVCache, Radix prefix caching, and Triton ops."""

    def __init__(
        self,
        model: QwenForCausalLM,
        scheduler_config: PagedSchedulerConfig | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        sched_cfg = scheduler_config or PagedSchedulerConfig()
        if (
            sched_cfg.use_triton
            and TRITON_AVAILABLE
            and self.device.type == "cuda"
            and sched_cfg.kv_cache_dtype == "fp8"
        ):
            check_fp8_triton_support(self.device)
        self.model.model.rotary_emb.ensure_cache(sched_cfg.max_model_len)
        self.kv_cache = PagedKVCache.from_config(
            self.model.config,
            num_blocks=sched_cfg.num_blocks,
            block_size=sched_cfg.block_size,
            dtype=self.dtype,
            device=self.device,
            kv_cache_dtype=sched_cfg.kv_cache_dtype,
        )
        self.block_manager = BlockManager(
            num_blocks=sched_cfg.num_blocks,
            block_size=sched_cfg.block_size,
            enable_prefix_caching=sched_cfg.enable_prefix_caching,
        )
        self.scheduler = PagedScheduler(sched_cfg, self.block_manager)
        self._next_seq_id = 0
        self.step_history: list[StepStats] = []
        self.cudagraph_replays: int = 0
        self.graph_runner: CUDAGraphRunner | None = None
        if sched_cfg.use_cudagraph:
            buckets = sched_cfg.cudagraph_batch_sizes or default_graph_batch_sizes(
                sched_cfg.max_num_seqs
            )
            self.graph_runner = CUDAGraphRunner(
                model=self.model,
                kv_cache=self.kv_cache,
                max_model_len=sched_cfg.max_model_len,
                batch_sizes=buckets,
                use_triton=sched_cfg.use_triton,
            )
            if self.device.type == "cuda":
                self.graph_runner.capture()

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path,
        scheduler_config: PagedSchedulerConfig | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        quantize: str | None = None,
        w4a16_group_size: int = 128,
    ) -> PagedEngine:
        if quantize not in (None, "w4a16"):
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None or 'w4a16'")
        sched_cfg = scheduler_config or PagedSchedulerConfig()
        dev = torch.device(device)
        if (
            sched_cfg.use_triton
            and TRITON_AVAILABLE
            and dev.type == "cuda"
            and sched_cfg.kv_cache_dtype == "fp8"
        ):
            check_fp8_triton_support(dev)
        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            model_dir = local_path
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(
                snapshot_download(
                    repo_id=str(model_id_or_dir),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                )
            )
        model = QwenForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            device=device,
            quantize=quantize,
            w4a16_group_size=w4a16_group_size,
        )
        tok_path = model_dir / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        return cls(model=model, scheduler_config=scheduler_config, tokenizer=tokenizer)

    def add_request(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        arrival_time_s: float | None = None,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            sampling_params=params or SamplingParams(),
            arrival_time_s=(
                arrival_time_s if arrival_time_s is not None else time.perf_counter()
            ),
        )
        self._next_seq_id += 1
        self.scheduler.add_sequence(seq)
        return seq

    def add_prompt(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        arrival_time_s: float | None = None,
    ) -> Sequence:
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded; call add_request() with token IDs.")
        return self.add_request(
            self.tokenizer.encode(prompt).ids,
            params=params,
            arrival_time_s=arrival_time_s,
        )

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.inference_mode()
    def step(self) -> StepStats | None:
        batch = self.scheduler.schedule()
        if batch.is_empty:
            return None

        block_size = self.scheduler.config.block_size
        packed_tokens: list[int] = []
        packed_positions: list[int] = []
        slot_mapping: list[int] = []

        decode_block_tables_list: list[list[int]] = []
        decode_context_lens_list: list[int] = []

        prefill_query_lens: list[int] = []
        prefill_start_positions: list[int] = []
        prefill_block_tables: list[tuple[int, ...]] = []

        sample_indices: list[int] = []
        sample_seqs: list[Sequence] = []

        offset = 0
        for item in batch.items:
            seq = item.seq
            start_pos = seq.num_computed_tokens

            if not item.is_prefill:
                packed_tokens.append(seq.output_ids[-1])
                packed_positions.append(start_pos)
                blk_id = seq.block_table[start_pos // block_size]
                slot_mapping.append(blk_id * block_size + (start_pos % block_size))
                kv_len = start_pos + 1
                num_blks = math.ceil(kv_len / block_size)
                decode_block_tables_list.append(seq.block_table[:num_blks])
                decode_context_lens_list.append(kv_len)
            else:
                all_toks = seq.all_tokens
                toks = all_toks[start_pos : start_pos + item.num_tokens]
                packed_tokens.extend(toks)
                for pos in range(start_pos, start_pos + item.num_tokens):
                    packed_positions.append(pos)
                    blk_id = seq.block_table[pos // block_size]
                    slot_mapping.append(blk_id * block_size + (pos % block_size))
                kv_len = start_pos + item.num_tokens
                num_blks = math.ceil(kv_len / block_size)
                prefill_query_lens.append(item.num_tokens)
                prefill_start_positions.append(start_pos)
                prefill_block_tables.append(tuple(seq.block_table[:num_blks]))

            if item.is_last_chunk:
                sample_indices.append(offset + item.num_tokens - 1)
                sample_seqs.append(seq)
            offset += item.num_tokens

        use_graph = (
            self.graph_runner is not None
            and not prefill_query_lens
            and len(decode_context_lens_list) > 0
            and select_graph_batch_size(
                len(decode_context_lens_list), self.graph_runner.batch_sizes
            )
            is not None
        )

        t0 = time.perf_counter()
        if use_graph:
            assert self.graph_runner is not None
            logits = self.graph_runner.replay_from_lists(
                input_ids=packed_tokens,
                position_ids=packed_positions,
                slot_mapping=slot_mapping,
                block_tables=decode_block_tables_list,
                context_lens=decode_context_lens_list,
            )
            self.cudagraph_replays += 1
        else:
            input_tensor = torch.tensor(packed_tokens, dtype=torch.long, device=self.device)
            pos_tensor = torch.tensor(packed_positions, dtype=torch.long, device=self.device)
            slot_tensor = torch.tensor(slot_mapping, dtype=torch.int32, device=self.device)

            if decode_context_lens_list:
                max_dec_blks = max(len(bt) for bt in decode_block_tables_list)
                padded_bt = [bt + [0] * (max_dec_blks - len(bt)) for bt in decode_block_tables_list]
                decode_bt_tensor: torch.Tensor | None = torch.tensor(
                    padded_bt, dtype=torch.int32, device=self.device
                )
                decode_ctx_tensor: torch.Tensor | None = torch.tensor(
                    decode_context_lens_list, dtype=torch.int32, device=self.device
                )
            else:
                decode_bt_tensor = None
                decode_ctx_tensor = None

            if prefill_query_lens:
                q_starts_list = [0]
                kv_lens_list: list[int] = []
                for ql, sp in zip(prefill_query_lens, prefill_start_positions, strict=True):
                    q_starts_list.append(q_starts_list[-1] + ql)
                    kv_lens_list.append(sp + ql)
                max_pre_blks = max(len(bt) for bt in prefill_block_tables)
                padded_pre_bt = [
                    list(bt) + [0] * (max_pre_blks - len(bt)) for bt in prefill_block_tables
                ]
                prefill_q_starts: torch.Tensor | None = torch.tensor(
                    q_starts_list, dtype=torch.int32, device=self.device
                )
                prefill_kv_lens: torch.Tensor | None = torch.tensor(
                    kv_lens_list, dtype=torch.int32, device=self.device
                )
                prefill_start_pos_tensor: torch.Tensor | None = torch.tensor(
                    prefill_start_positions, dtype=torch.int32, device=self.device
                )
                prefill_bt_tensor: torch.Tensor | None = torch.tensor(
                    padded_pre_bt, dtype=torch.int32, device=self.device
                )
                prefill_max_q_len = max(prefill_query_lens)
            else:
                prefill_q_starts = None
                prefill_kv_lens = None
                prefill_start_pos_tensor = None
                prefill_bt_tensor = None
                prefill_max_q_len = 0

            sample_all_tokens = not prefill_query_lens and len(sample_indices) == len(packed_tokens)
            sample_indices_tensor: torch.Tensor | None = (
                None
                if sample_all_tokens
                else torch.tensor(sample_indices, dtype=torch.long, device=self.device)
            )
            meta = PagedBatchMetadata(
                slot_mapping=slot_tensor,
                num_decode_seqs=len(decode_context_lens_list),
                decode_block_tables=decode_bt_tensor,
                decode_context_lens=decode_ctx_tensor,
                prefill_query_lens=tuple(prefill_query_lens),
                prefill_start_positions=tuple(prefill_start_positions),
                prefill_block_tables=tuple(prefill_block_tables),
                sample_indices=tuple(sample_indices),
                use_triton=self.scheduler.config.use_triton,
                sample_all_tokens=sample_all_tokens,
                prefill_q_starts=prefill_q_starts,
                prefill_kv_lens=prefill_kv_lens,
                prefill_start_pos_tensor=prefill_start_pos_tensor,
                prefill_block_tables_tensor=prefill_bt_tensor,
                prefill_max_q_len=prefill_max_q_len,
                sample_indices_tensor=sample_indices_tensor,
            )
            logits = self.model.forward_paged(
                input_ids=input_tensor,
                position_ids=pos_tensor,
                kv_cache=self.kv_cache,
                meta=meta,
            )

        prefix_cache_enabled = self.block_manager.enable_prefix_caching
        for item in batch.items:
            old_computed = item.seq.num_computed_tokens
            new_computed = old_computed + item.num_tokens
            item.seq.num_computed_tokens = new_computed
            if prefix_cache_enabled and (new_computed // block_size) > (old_computed // block_size):
                self.scheduler.post_step_register_blocks(item.seq)

        sampled_ids = sample_batch(logits, [s.sampling_params for s in sample_seqs])
        if not sample_seqs:
            _sync_device(self.device)
        now = time.perf_counter()

        emitted: list[tuple[int, int]] = []
        eos_default = self.model.config.eos_token_id
        max_model_len = self.scheduler.config.max_model_len

        for seq, tok_id in zip(sample_seqs, sampled_ids, strict=True):
            seq.output_ids.append(tok_id)
            if seq.first_token_time_s is None:
                seq.first_token_time_s = now
            seq.token_timestamps_s.append(now)
            emitted.append((seq.seq_id, tok_id))

            stop_ids = (
                set() if seq.sampling_params.ignore_eos else set(seq.sampling_params.stop_token_ids)
            )
            if not seq.sampling_params.ignore_eos and eos_default is not None:
                stop_ids.add(eos_default)

            done = (
                tok_id in stop_ids
                or len(seq.output_ids) >= seq.sampling_params.max_new_tokens
                or seq.total_len >= max_model_len
            )
            if done:
                self.scheduler.finish_sequence(seq, finish_time_s=now)

        step_stats = StepStats(
            step_time_s=now - t0,
            total_tokens=batch.total_tokens,
            num_decode_seqs=batch.num_decode_seqs,
            num_prefill_seqs=batch.num_prefill_seqs,
            emitted_tokens=emitted,
        )
        self.step_history.append(step_stats)
        return step_stats

    def run_to_completion(self) -> list[Sequence]:
        while self.has_unfinished_requests():
            self.step()
        return list(self.scheduler.finished)
