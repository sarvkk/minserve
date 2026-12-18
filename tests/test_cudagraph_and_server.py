from __future__ import annotations

import asyncio
import json

import httpx
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from minserve.config import ModelConfig
from minserve.cudagraph import default_graph_batch_sizes, select_graph_batch_size
from minserve.engine import MinimalEngine, PagedEngine
from minserve.kernels.paged_ops import fused_rope_and_kv_write_ref, paged_decode_attention_ref
from minserve.kv_cache import PagedKVCache
from minserve.model import QwenForCausalLM, RotaryEmbedding
from minserve.sampler import SamplingParams
from minserve.scheduler import PagedSchedulerConfig
from minserve.server import ChatMessage, create_app, format_chat_messages


def _build_test_tokenizer(vocab_size: int = 256) -> Tokenizer:
    vocab: dict[str, int] = {"<unk>": 0, "<pad>": 1, "<eos>": 2}
    words = [
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "hello",
        "world",
        "paged",
        "attention",
        "cuda",
        "graph",
    ]
    for idx, w in enumerate(words, start=3):
        vocab[w] = idx
    for tok_id in range(len(vocab), vocab_size):
        vocab[f"t{tok_id}"] = tok_id
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return tok


def test_negative_slot_mapping_does_not_corrupt_kv_cache() -> None:
    torch.manual_seed(0)
    num_blocks, block_size = 4, 4
    h_q, h_kv, head_dim = 4, 2, 16
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=num_blocks,
        num_kv_heads=h_kv,
        block_size=block_size,
        head_dim=head_dim,
        dtype=torch.float32,
        device="cpu",
    )
    sentinel = 42.5
    cache.k_cache[0].fill_(sentinel)
    cache.v_cache[0].fill_(sentinel)
    k_orig = cache.k_cache[0].clone()
    v_orig = cache.v_cache[0].clone()

    rope = RotaryEmbedding(head_dim, rope_theta=10_000.0)
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    cos, sin = rope.forward_1d(pos, dtype=torch.float32)

    q = torch.randn((4, h_q, head_dim))
    k = torch.randn((4, h_kv, head_dim))
    v = torch.randn((4, h_kv, head_dim))
    slots = torch.tensor([2, -1, 5, -1], dtype=torch.int32)

    q_out = fused_rope_and_kv_write_ref(
        q, k, v, cos, sin, cache.k_cache[0], cache.v_cache[0], slots
    )
    assert q_out.shape == (4, h_q, head_dim)

    # Slot 2 is (block=0, off=2), slot 5 is (block=1, off=1); every other entry must stay sentinel
    changed_k = (cache.k_cache[0] != sentinel).nonzero(as_tuple=False)
    changed_pairs = {(int(r[0]), int(r[2])) for r in changed_k}
    assert changed_pairs == {(0, 2), (1, 1)}
    assert torch.equal(cache.k_cache[0][0, :, 0, :], k_orig[0, :, 0, :])
    assert torch.equal(cache.v_cache[0][0, :, 0, :], v_orig[0, :, 0, :])

    # Zero context_lens padded rows must return zeros without accessing invalid blocks
    bt = torch.tensor([[0, 1], [999, 999]], dtype=torch.int32)
    ctx = torch.tensor([3, 0], dtype=torch.int32)
    out = paged_decode_attention_ref(
        q[:2], cache.k_cache[0], cache.v_cache[0], bt, ctx, scale=1.0 / (head_dim**0.5)
    )
    assert torch.all(out[1] == 0)
    assert torch.isfinite(out[0]).all()


def test_graph_bucket_helpers() -> None:
    assert default_graph_batch_sizes(8) == (1, 2, 4, 8)
    assert default_graph_batch_sizes(6) == (1, 2, 4, 6)
    assert select_graph_batch_size(1, (1, 2, 4, 6)) == 1
    assert select_graph_batch_size(3, (1, 2, 4, 6)) == 4
    assert select_graph_batch_size(5, (1, 2, 4, 6)) == 6
    assert select_graph_batch_size(7, (1, 2, 4, 6)) is None


def test_cudagraph_runner_padding_parity_on_cpu() -> None:
    torch.manual_seed(31)
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()

    minimal = MinimalEngine(model)
    eager = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=64,
            block_size=4,
            num_blocks=32,
            use_triton=False,
            use_cudagraph=False,
        ),
    )
    graphed = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=64,
            block_size=4,
            num_blocks=32,
            use_triton=False,
            use_cudagraph=True,
            cudagraph_batch_sizes=(1, 2, 4),
        ),
    )

    prompts = [
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24, 25],
        [30, 31, 32, 33, 34, 35, 36],
    ]
    # 3 concurrent sequences pad to bucket 4; different max_new_tokens transitions 3 -> 2 -> 1
    max_new = [10, 6, 8]

    eager_seqs = [
        eager.add_request(p, SamplingParams(max_new_tokens=n))
        for p, n in zip(prompts, max_new, strict=True)
    ]
    graph_seqs = [
        graphed.add_request(p, SamplingParams(max_new_tokens=n))
        for p, n in zip(prompts, max_new, strict=True)
    ]
    eager.run_to_completion()
    graphed.run_to_completion()

    assert graphed.cudagraph_replays > 0
    graphed.block_manager.assert_invariants()
    assert graphed.block_manager.num_available_blocks == 32

    for p, n, es, gs in zip(prompts, max_new, eager_seqs, graph_seqs, strict=True):
        ref = minimal.generate_ids(p, SamplingParams(max_new_tokens=n)).output_ids
        assert es.output_ids == ref
        assert gs.output_ids == ref


def test_openai_http_endpoints_and_sse_streaming() -> None:
    torch.manual_seed(77)
    cfg = ModelConfig(**{**ModelConfig.tiny().__dict__, "eos_token_id": None})
    model = QwenForCausalLM(cfg).eval()
    tokenizer = _build_test_tokenizer(cfg.vocab_size)

    engine = PagedEngine(
        model,
        scheduler_config=PagedSchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=128,
            block_size=4,
            num_blocks=64,
            use_triton=False,
            use_cudagraph=True,
        ),
        tokenizer=tokenizer,
    )
    app = create_app(engine, model_name="tiny-qwen")

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Health & models
                h = await client.get("/health")
                assert h.status_code == 200
                h_data = h.json()
                assert h_data["status"] == "ok"
                assert h_data["kv_blocks_total"] == 64

                m = await client.get("/v1/models")
                assert m.status_code == 200
                assert m.json()["data"][0]["id"] == "tiny-qwen"

                # Non-streaming completion
                c_resp = await client.post(
                    "/v1/completions",
                    json={"model": "tiny-qwen", "prompt": "hello world", "max_tokens": 6},
                )
                assert c_resp.status_code == 200
                c_json = c_resp.json()
                assert c_json["object"] == "text_completion"
                expected_text = c_json["choices"][0]["text"]
                assert c_json["usage"]["completion_tokens"] == 6

                # Streaming SSE completion must match non-streaming text
                streamed_parts: list[str] = []
                saw_done = False
                async with client.stream(
                    "POST",
                    "/v1/completions",
                    json={
                        "model": "tiny-qwen",
                        "prompt": "hello world",
                        "max_tokens": 6,
                        "stream": True,
                    },
                ) as s_resp:
                    assert s_resp.status_code == 200
                    async for line in s_resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[len("data: ") :]
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        obj = json.loads(payload)
                        streamed_parts.append(obj["choices"][0]["text"])
                assert saw_done
                assert "".join(streamed_parts) == expected_text

                # Chat completions (non-streaming & streaming)
                messages = [{"role": "user", "content": "paged attention"}]
                chat_resp = await client.post(
                    "/v1/chat/completions",
                    json={"model": "tiny-qwen", "messages": messages, "max_tokens": 5},
                )
                assert chat_resp.status_code == 200
                chat_text = chat_resp.json()["choices"][0]["message"]["content"]

                chat_stream_parts: list[str] = []
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "tiny-qwen",
                        "messages": messages,
                        "max_tokens": 5,
                        "stream": True,
                    },
                ) as cs_resp:
                    assert cs_resp.status_code == 200
                    async for line in cs_resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[len("data: ") :]
                        if payload == "[DONE]":
                            break
                        obj = json.loads(payload)
                        chat_stream_parts.append(obj["choices"][0]["delta"].get("content", ""))
                assert "".join(chat_stream_parts) == chat_text

                # Concurrent batching across 4 simultaneous requests
                prompts = [
                    "hello world",
                    "paged attention",
                    "cuda graph",
                    "hello paged world",
                ]
                concurrent_resps = await asyncio.gather(
                    *[
                        client.post(
                            "/v1/completions",
                            json={"model": "tiny-qwen", "prompt": p, "max_tokens": 5},
                        )
                        for p in prompts
                    ]
                )
                for p, resp in zip(prompts, concurrent_resps, strict=True):
                    assert resp.status_code == 200
                    seq_ref = MinimalEngine(model, tokenizer).generate(
                        p, SamplingParams(max_new_tokens=5, temperature=0.0)
                    )
                    assert resp.json()["choices"][0]["text"] == tokenizer.decode(
                        seq_ref.output_ids, skip_special_tokens=True
                    )

                # ChatML formatting sanity
                fmt = format_chat_messages([ChatMessage(role="user", content="hi")])
                assert fmt.startswith("<|im_start|>user\nhi<|im_end|>")
                assert fmt.endswith("<|im_start|>assistant\n")

    asyncio.run(_run())
    engine.block_manager.assert_invariants()
    assert engine.block_manager.num_available_blocks == 64
