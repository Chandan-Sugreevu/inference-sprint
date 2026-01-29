# Inference Sprint (vLLM + FastAPI)

## What this repo is
Local GPU LLM inference serving using vLLM (OpenAI-compatible API) plus a FastAPI wrapper that adds metrics logging and benchmarking.

## Services
- vLLM server: http://localhost:8000
- Wrapper API: http://localhost:8001
  - POST /generate (returns text + latency + tok/s)
  - POST /stream (SSE streaming)

## Benchmarks (RTX 5060 Laptop GPU, WSL2, vLLM 0.14.1, FP16, max_len=1024)

Test: FastAPI wrapper (port 8001) calling vLLM (port 8000) using `/generate`  
Prompt: “In 2 sentences: define LLM prefill and decode in the context of transformer inference. Mention KV cache.”  
Max tokens: 128

| Concurrency | Requests | p50 latency (ms) | p95 latency (ms) |   RPS | Total tokens | Tokens/sec |
|-----------:|---------:|-----------------:|-----------------:|------:|------------:|-----------:|
| 1          | 10       | 2869.4           | 3778.2           | 0.357 | 963         | 34.388     |
| 4          | 20       | 2726.6           | 3656.1           | 1.302 | 1870        | 121.748    |
| 8          | 40       | 2060.7           | 3751.1           | 2.827 | 3419        | 241.631    |

## What this proves
Tokens/sec scales ~7.0× from concurrency 1 → 8 (34.388 → 241.631), showing continuous batching increases GPU utilization. Latency tradeoff shows up at higher concurrency (queueing).

## How to run
Open two terminals: one for vLLM (8000), one for the wrapper (8001).

### 1) Start vLLM (port 8000)
```bash
conda activate infer
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=$HOME/.cache/huggingface

MODEL_PATH="$HF_HOME/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

vllm serve "$MODEL_PATH" \
  --dtype float16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.85 \
  --port 8000
```

### 2) Start the wrapper API (port 8001)
```bash
conda activate infer
cd ~/projects/inference-sprint
uvicorn app:app --host 0.0.0.0 --port 8001
```

### 3) Sanity check (confirm it works)
```bash
curl -s http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Say hello in one sentence.","max_tokens":32,"temperature":0.2}'
```
## Stop
Press `Ctrl+C` in each terminal.