from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from minserve.engine import PagedEngine
from minserve.kernels.w4a16_ops import W4A16Linear
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig


class CompletionRequest(BaseModel):
    model: str = "minserve"
    prompt: str | None = None
    prompt_token_ids: list[int] | None = None
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "minserve"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False


def format_chat_messages(messages: list[ChatMessage]) -> str:
    """Format OpenAI chat messages into Qwen ChatML prompt format."""
    parts = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class AsyncPagedEngine:
    """Async continuous-batching step loop bridging FastAPI SSE streams and PagedEngine."""

    def __init__(self, engine: PagedEngine) -> None:
        self.engine = engine
        self._queues: dict[int, asyncio.Queue[int | None]] = {}
        self._new_request_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopped = False
        self._last_finished_idx = 0

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopped = False
        self._new_request_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopped = True
        if self._new_request_event is not None:
            self._new_request_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        assert self._new_request_event is not None
        while not self._stopped:
            if not self.engine.has_unfinished_requests():
                self._new_request_event.clear()
                if not self.engine.has_unfinished_requests():
                    await self._new_request_event.wait()
                    continue

            stats = self.engine.step()
            if stats is not None:
                for seq_id, tok_id in stats.emitted_tokens:
                    q = self._queues.get(seq_id)
                    if q is not None:
                        q.put_nowait(tok_id)

            finished = self.engine.scheduler.finished
            while self._last_finished_idx < len(finished):
                seq = finished[self._last_finished_idx]
                self._last_finished_idx += 1
                q = self._queues.get(seq.seq_id)
                if q is not None:
                    q.put_nowait(None)

            # Yield to event loop so concurrent arrivals join the next batch
            await asyncio.sleep(0)

    async def generate_stream(
        self, prompt_ids: list[int], params: SamplingParams
    ) -> AsyncIterator[int]:
        if self._task is None or self._task.done():
            self.start()
        assert self._new_request_event is not None

        seq = self.engine.add_request(prompt_ids, params)
        q: asyncio.Queue[int | None] = asyncio.Queue()
        self._queues[seq.seq_id] = q
        self._new_request_event.set()

        try:
            while True:
                tok_id = await q.get()
                if tok_id is None:
                    break
                yield tok_id
        finally:
            self._queues.pop(seq.seq_id, None)


def _decode_ids(engine: PagedEngine, token_ids: list[int]) -> str:
    if engine.tokenizer is not None:
        return engine.tokenizer.decode(token_ids, skip_special_tokens=True)
    return " ".join(str(t) for t in token_ids)


def create_app(engine: PagedEngine, model_name: str = "minserve") -> FastAPI:
    async_engine = AsyncPagedEngine(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async_engine.start()
        try:
            yield
        finally:
            await async_engine.stop()

    app = FastAPI(title="minserve", version="0.1.0", lifespan=lifespan)
    app.state.async_engine = async_engine

    @app.get("/health")
    async def health() -> dict:
        has_w4a16 = any(isinstance(m, W4A16Linear) for m in engine.model.modules())
        return {
            "status": "ok",
            "model": model_name,
            "quantization": "w4a16" if has_w4a16 else None,
            "kv_cache_dtype": engine.kv_cache.kv_cache_dtype,
            "running_requests": len(engine.scheduler.running),
            "waiting_requests": len(engine.scheduler.waiting),
            "kv_blocks_available": engine.block_manager.num_available_blocks,
            "kv_blocks_total": engine.block_manager.num_blocks,
            "prefix_cache_hit_rate": engine.block_manager.prefix_cache_hit_rate,
            "cudagraph_captured": bool(engine.graph_runner and engine.graph_runner.is_captured),
            "cudagraph_replays": engine.cudagraph_replays,
        }

    @app.get("/v1/models")
    async def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "owned_by": "minserve",
                }
            ],
        }

    async def _run_non_streaming(prompt_ids: list[int], params: SamplingParams) -> list[int]:
        out: list[int] = []
        async for tok in async_engine.generate_stream(prompt_ids, params):
            out.append(tok)
        return out

    async def _sse_text_deltas(
        prompt_ids: list[int],
        params: SamplingParams,
    ) -> AsyncIterator[tuple[str, bool]]:
        """Yields (text_delta, is_first) without splitting multi-byte UTF-8 sequences."""
        generated: list[int] = []
        emitted_text = ""
        is_first = True

        async for tok in async_engine.generate_stream(prompt_ids, params):
            generated.append(tok)
            full_text = _decode_ids(engine, generated)
            delta = full_text[len(emitted_text) :]
            if delta and not delta.endswith("\ufffd"):
                emitted_text = full_text
                yield delta, is_first
                is_first = False
            elif engine.tokenizer is None:
                delta_sep = ("" if is_first else " ") + str(tok)
                yield delta_sep, is_first
                is_first = False

        if engine.tokenizer is not None:
            full_text = _decode_ids(engine, generated)
            tail = full_text[len(emitted_text) :]
            if tail:
                yield tail, is_first

    def _encode_prompt(prompt: str | None, prompt_token_ids: list[int] | None) -> list[int]:
        if prompt_token_ids is not None:
            if not prompt_token_ids:
                raise HTTPException(status_code=400, detail="prompt_token_ids must be non-empty")
            return list(prompt_token_ids)
        if prompt is None:
            raise HTTPException(status_code=400, detail="prompt or prompt_token_ids is required")
        if engine.tokenizer is None:
            raise HTTPException(
                status_code=400,
                detail="No tokenizer loaded; provide prompt_token_ids instead.",
            )
        ids = engine.tokenizer.encode(prompt).ids
        if not ids:
            raise HTTPException(status_code=400, detail="Encoded prompt is empty")
        return ids

    @app.post("/v1/completions", response_model=None)
    async def completions(req: CompletionRequest):
        prompt_ids = _encode_prompt(req.prompt, req.prompt_token_ids)
        if len(prompt_ids) > engine.scheduler.config.max_model_len:
            raise HTTPException(status_code=400, detail="Prompt exceeds max_model_len")

        params = SamplingParams(
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
        )
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not req.stream:
            out_ids = await _run_non_streaming(prompt_ids, params)
            return {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "text": _decode_ids(engine, out_ids),
                        "finish_reason": "length" if len(out_ids) >= req.max_tokens else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(out_ids),
                    "total_tokens": len(prompt_ids) + len(out_ids),
                },
            }

        async def event_stream() -> AsyncIterator[str]:
            async for delta, _ in _sse_text_deltas(prompt_ids, params):
                chunk = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            final_chunk = {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(req: ChatCompletionRequest):
        formatted = format_chat_messages(req.messages)
        prompt_ids = _encode_prompt(formatted, None)
        if len(prompt_ids) > engine.scheduler.config.max_model_len:
            raise HTTPException(status_code=400, detail="Chat prompt exceeds max_model_len")

        params = SamplingParams(
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not req.stream:
            out_ids = await _run_non_streaming(prompt_ids, params)
            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": _decode_ids(engine, out_ids)},
                        "finish_reason": "length" if len(out_ids) >= req.max_tokens else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(out_ids),
                    "total_tokens": len(prompt_ids) + len(out_ids),
                },
            }

        async def event_stream() -> AsyncIterator[str]:
            async for delta, is_first in _sse_text_deltas(prompt_ids, params):
                delta_obj: dict[str, str] = {"content": delta}
                if is_first:
                    delta_obj["role"] = "assistant"
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            final_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="OpenAI-compatible HTTP/SSE server for minserve.")
    parser.add_argument("--model", required=True, help="HF repo ID or local model directory.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--chunk-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--cudagraph", action="store_true")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--quantize", default="none", choices=["none", "w4a16"])
    parser.add_argument("--w4a16-group-size", type=int, default=128)
    parser.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "fp8", "int8"])
    args = parser.parse_args()

    sched_cfg = PagedSchedulerConfig(
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.chunk_budget,
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        enable_chunked_prefill=True,
        enable_prefix_caching=not args.no_prefix_cache,
        use_triton=True,
        use_cudagraph=args.cudagraph,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    engine = PagedEngine.from_pretrained(
        args.model,
        scheduler_config=sched_cfg,
        dtype=getattr(torch, args.dtype),
        device=args.device,
        quantize=None if args.quantize == "none" else args.quantize,
        w4a16_group_size=args.w4a16_group_size,
    )
    app = create_app(engine, model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
