import time
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Explain LLM inference (prefill vs decode) in 5 bullet points."

llm = LLM(
    model=MODEL,
    dtype="float16",
    max_model_len=1024,
    gpu_memory_utilization=0.85,
    enforce_eager=True,
)

params = SamplingParams(temperature=0.2, max_tokens=256)

def run_once(tag: str):
    t0 = time.perf_counter()
    out = llm.generate([PROMPT], params)
    t1 = time.perf_counter()
    num_tokens = len(out[0].outputs[0].token_ids)
    secs = t1 - t0
    print(f"{tag} tokens: {num_tokens}  seconds: {secs:.3f}  tok/s: {num_tokens/secs:.2f}")

run_once("run1")
run_once("run2")
