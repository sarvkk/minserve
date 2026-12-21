# How to run minserve

This guide covers local CPU installation, roofline calculation, the HTTP SSE server, and Google Colab GPU benchmark runs (L4 and A100-80GB).

## Install and verify on CPU

If you develop on a machine without an NVIDIA GPU, install the CPU-only PyTorch wheel to keep dependencies small.

1. Sync the environment with CPU PyTorch, dev tools, and server packages.

```bash
uv sync --extra cpu --extra dev --extra server
```

2. Run the test suite to verify parity, Radix eviction, CUDA Graph padding, HTTP SSE, and speculative sampling.

```bash
uv run pytest -v
```

The test run reports `96 passed` across `9` test files.

3. Run the linter.

```bash
uv run ruff check .
```

## Compute an analytical roofline table

1. Print the decode and prefill roofline for a model preset and GPU target.

```bash
uv run python -m benchmarks.roofline_report --model qwen2.5-3b --gpu L4 --context-len 2048
```

2. To model quantized weights or compare a measured decode speed against the HBM ceiling, pass `--weight-bytes`, `--kv-bytes`, and `--measured-tok-s`.

```bash
uv run python -m benchmarks.roofline_report --model qwen2.5-3b --gpu L4 --weight-bytes 0.5 --kv-bytes 1.0 --measured-tok-s 37.3
```

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--model` | `qwen2.5-3b` | Preset in `PRESET_CONFIGS` (`qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-3b`, `qwen2.5-7b`, `qwen3-4b`) |
| `--gpu` | `L4` | Hardware spec (`T4`, `L4`, `A100-40GB`, `A100-80GB`, `H100-PCIe`, `H100-80GB`) |
| `--context-len` | `2048` | Sequence context length in tokens |
| `--weight-bytes` | `2.0` | Bytes per weight parameter (`2.0` for FP16 or BF16, `1.0` for FP8 or INT8, `0.5` for INT4) |
| `--kv-bytes` | `2.0` | Bytes per KV cache element |
| `--measured-tok-s` | `None` | Measured `B=1` decode rate to compare against the HBM ceiling |

## Run the OpenAI-compatible HTTP server

1. Start the server on a CUDA GPU with CUDA Graphs enabled, or pass `--device cpu --dtype float32` on CPU. Add `--quantize w4a16 --w4a16-group-size 128` for INT4 weight-only projections and `--kv-cache-dtype int8` (all GPUs including A100) or `--kv-cache-dtype fp8` (Ada and Hopper `sm >= 8.9` only) for 8-bit paged KV caches.

```bash
uv run minserve-serve --model Qwen/Qwen2.5-3B-Instruct --cudagraph --quantize w4a16 --kv-cache-dtype int8 --port 8000
```

2. Check readiness and block allocator stats on `/health`.

```bash
curl -s http://127.0.0.1:8000/health
```

3. Stream a text completion from `/v1/completions`.

```bash
curl -N http://127.0.0.1:8000/v1/completions \
	-H "Content-Type: application/json" \
	-d '{"model":"Qwen/Qwen2.5-3B-Instruct","prompt":"PagedAttention avoids","max_tokens":48,"stream":true}'
```

4. Stream a chat completion formatted in ChatML from `/v1/chat/completions`.

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
	-H "Content-Type: application/json" \
	-d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"Explain CUDA Graph buckets."}],"max_tokens":64,"stream":true}'
```

## Run benchmarks on a Google Colab GPU

An idle Colab GPU keeps burning compute units until you terminate the assignment. Always wrap remote runs in an `EXIT` trap and verify zero active sessions with `colab sessions` when the command returns.

1. Run a CPU dry-run of the target benchmark script first so you catch syntax or flag errors locally at zero compute cost.

```bash
uv run python -m benchmarks.bench_m5_speculative --max-new-tokens 32 --k-values 2 4
```

2. Package the local source tree without `.venv` or caches.

```bash
tar -czf /tmp/minserve.tar.gz pyproject.toml LICENSE README.md src benchmarks
```

3. Allocate an `L4` (or `A100`) session, install the package with `--no-deps` on top of Colab's preinstalled CUDA PyTorch and Triton, run the script, download the output JSON, and stop the session on exit.

```bash
set -euo pipefail
mkdir -p results
cleanup() {
	colab stop -s bench || true
}
trap cleanup EXIT

colab new --gpu L4 -s bench
colab upload /tmp/minserve.tar.gz /content/minserve.tar.gz -s bench

cat <<'PY' > /tmp/run_bench.py
import subprocess
import sys

for cmd in [
	["rm", "-rf", "/content/minserve"],
	["mkdir", "-p", "/content/minserve"],
	["tar", "-xzf", "/content/minserve.tar.gz", "-C", "/content/minserve"],
	[sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "/content/minserve"],
]:
	subprocess.run(cmd, check=True)

proc = subprocess.Popen(
	[
		sys.executable, "-u", "-m", "benchmarks.bench_m5_speculative",
		"--target-model", "Qwen/Qwen2.5-3B-Instruct",
		"--draft-model", "Qwen/Qwen2.5-0.5B-Instruct",
		"--k-values", "2", "4", "6",
		"--ngram-size", "3",
		"--ngram-k", "5",
		"--max-new-tokens", "128",
		"--output", "/content/m5_l4_speculative.json",
	],
	cwd="/content/minserve",
	stdout=subprocess.PIPE,
	stderr=subprocess.STDOUT,
	text=True,
	bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
	print(line, end="", flush=True)
if proc.wait() != 0:
	raise SystemExit(proc.returncode)
PY

colab exec -s bench --timeout 360 -f /tmp/run_bench.py
colab download /content/m5_l4_speculative.json results/m5_l4_speculative.json -s bench
```

Running `benchmarks.*` in a subprocess with `sys.executable -u` streams lines over `iopub` and avoids `ipykernel` event-loop conflicts in `benchmarks/bench_m4_cudagraph_vllm.py`. If you run `bench_m4_cudagraph_vllm.py` on Colab, install `fastapi`, `httpx`, and `uvicorn` when absent.

4. Confirm zero active Colab sessions and check your remaining balance.

```bash
colab sessions && colab usage
```

### Benchmark script inventory

| Script | Local CPU dry-run | GPU command target |
| :--- | :--- | :--- |
| [bench_m1_baseline.py](../benchmarks/bench_m1_baseline.py) | `uv run python -m benchmarks.bench_m1_baseline --help` | `--model Qwen/Qwen2.5-3B-Instruct --max-new-tokens 128 --runs 3` |
| [bench_m2_serving.py](../benchmarks/bench_m2_serving.py) | `uv run python -m benchmarks.bench_m2_serving --num-requests 16` | `--model Qwen/Qwen2.5-3B-Instruct --num-requests 16` |
| [bench_m3_paged.py](../benchmarks/bench_m3_paged.py) | `uv run python -m benchmarks.bench_m3_paged --num-requests 8` | `--model Qwen/Qwen2.5-3B-Instruct --num-requests 16 --prefix-len 256` |
| [bench_m4_cudagraph_vllm.py](../benchmarks/bench_m4_cudagraph_vllm.py) | `uv run python -m benchmarks.bench_m4_cudagraph_vllm --batches 1 2 4 --decode-steps 16` | `--model Qwen/Qwen2.5-3B-Instruct --batches 1 2 4 8 16` |
| [bench_m5_speculative.py](../benchmarks/bench_m5_speculative.py) | `uv run python -m benchmarks.bench_m5_speculative --max-new-tokens 32 --k-values 2 4` | `--target-model Qwen/Qwen2.5-3B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct` |
| [bench_m6_fusion.py](../benchmarks/bench_m6_fusion.py) | `uv run python -m benchmarks.bench_m6_fusion --device cpu` | `--output /content/m6_kernels.json` |
| [bench_m7_quant.py](../benchmarks/bench_m7_quant.py) | `uv run python -m benchmarks.bench_m7_quant --device cpu` | `--device cuda --run-model --batches 1,4,8,16,32,64 --output /content/a100_m7_quant.json` |
| [bench_vllm_comparison.py](../benchmarks/bench_vllm_comparison.py) | `uv run python -m benchmarks.bench_vllm_comparison --runner make-workload --workload /tmp/w.json --output /tmp/o.json --batches 1 2 4 --prompt-len 16 --decode-tokens 16 --prefix-requests 4 --prefix-len 32 --prefix-output-len 16 --vocab-size 256` | Run `--runner make-workload`, `--runner minserve`, `--runner vllm` (in a Python 3.12 `uv` venv), and `--runner merge`. Pass `--batches 1 4 8 16 32 64` on A100-80GB |
