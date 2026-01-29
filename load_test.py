import argparse, asyncio, time, statistics, json
import httpx

URL = "http://localhost:8001/generate"
PROMPT = "In 2 sentences: define LLM prefill and decode in the context of transformer inference. Mention KV cache."

async def one(client, max_tokens: int):
    t0 = time.perf_counter()
    r = await client.post(URL, json={"prompt": PROMPT, "max_tokens": max_tokens, "temperature": 0.2})
    r.raise_for_status()
    t1 = time.perf_counter()
    data = r.json()
    return (t1 - t0), data.get("tokens_out") or 0

async def run(concurrency: int, requests: int, max_tokens: int):
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=300.0, limits=limits) as client:
        sem = asyncio.Semaphore(concurrency)

        async def task():
            async with sem:
                return await one(client, max_tokens)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[task() for _ in range(requests)])
        t1 = time.perf_counter()

    latencies = [x[0] for x in results]
    toks = [x[1] for x in results]
    total_time = t1 - t0
    total_tokens = sum(toks)

    def pct(p): return statistics.quantiles(latencies, n=100)[p-1]  # p in 1..99

    out = {
        "concurrency": concurrency,
        "requests": requests,
        "max_tokens": max_tokens,
        "wall_s": round(total_time, 3),
        "rps": round(requests / total_time, 3),
        "p50_ms": round(pct(50)*1000, 1),
        "p95_ms": round(pct(95)*1000, 1),
        "avg_ms": round(statistics.mean(latencies)*1000, 1),
        "total_tokens": total_tokens,
        "tok_per_s": round(total_tokens / total_time, 3),
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--max_tokens", type=int, default=128)
    args = ap.parse_args()
    asyncio.run(run(args.concurrency, args.requests, args.max_tokens))
