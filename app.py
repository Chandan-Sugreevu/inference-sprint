import json, time, os
from typing import List, Optional, Dict, Any

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_ID = os.getenv("MODEL_ID", "/home/chandan/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306")

app = FastAPI(title="Inference Wrapper")

def log_event(obj: Dict[str, Any]) -> None:
    os.makedirs("logs", exist_ok=True)
    with open("logs/metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/generate")
async def generate(payload: Dict[str, Any]):
    prompt = payload.get("prompt", "Say hello.")
    max_tokens = int(payload.get("max_tokens", 128))
    temperature = float(payload.get("temperature", 0.2))

    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False
    }

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{VLLM_URL}/v1/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
    t1 = time.perf_counter()

    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    tokens_out = usage.get("completion_tokens")
    latency_ms = (t1 - t0) * 1000.0
    tok_per_s = (tokens_out / (t1 - t0)) if tokens_out else None

    log_event({
        "ts": time.time(),
        "endpoint": "generate",
        "latency_ms": round(latency_ms, 3),
        "completion_tokens": tokens_out,
        "tok_per_s": round(tok_per_s, 3) if tok_per_s else None,
        "max_tokens": max_tokens,
        "temperature": temperature,
    })

    return {
        "text": text,
        "latency_ms": round(latency_ms, 3),
        "tokens_out": tokens_out,
        "tok_per_s": round(tok_per_s, 3) if tok_per_s else None,
    }

@app.post("/stream")
async def stream(payload: Dict[str, Any]):
    prompt = payload.get("prompt", "Explain prefill vs decode.")
    max_tokens = int(payload.get("max_tokens", 128))
    temperature = float(payload.get("temperature", 0.2))

    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True
    }

    async def event_gen():
        t0 = time.perf_counter()
        tokens = 0
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{VLLM_URL}/v1/chat/completions", json=body) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    chunk = line[len("data: "):]
                    if chunk.strip() == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk)
                        delta = obj["choices"][0]["delta"].get("content", "")
                        if delta:
                            tokens += 1
                            yield f"data: {delta}\n\n"
                    except Exception:
                        continue

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0
        tok_per_s = tokens / (t1 - t0) if (t1 - t0) > 0 else None
        log_event({
            "ts": time.time(),
            "endpoint": "stream",
            "latency_ms": round(latency_ms, 3),
            "tokens_chunks": tokens,
            "tok_per_s": round(tok_per_s, 3) if tok_per_s else None,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })

    return StreamingResponse(event_gen(), media_type="text/event-stream")
