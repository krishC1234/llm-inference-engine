# LLM Inference Engine

A single-GPU LLM engine with continuous batching and a paged KV cache.

## Run

```sh
python -m pip install -r requirements.txt
python main.py
```

## Benchmark

```sh
python -m benchmarks.bench_single_request             # KV cache
python -m benchmarks.bench_single_request --uncached  # Uncached baseline
python -m benchmarks.bench_batch                   # Static batching
python -m benchmarks.bench_batch --continuous      # Continuous batching (run static first)
python -m benchmarks.bench_paged                   # KV cache capacity (run static first)
```

Results go in `results/`.

## Improvements

TinyLlama 1.1B FP16 on an RTX 5070 Ti.

- **KV caching** made measured generation time grow nearly linearly instead of roughly quadratically over the tested range. Generating 2,000 tokens took **8.45 s**, down from **59.55 s** uncached. Attention still reads the growing KV history.
- **Packed continuous batching** reached **581 tokens/s** and met both latency targets for **768/768 requests**. On the same 10 arrivals/s trace, static batching reached **460 tokens/s** and **11/768**, and running one request at a time reached **160 tokens/s** and **3/768**. 
- **Paged KV cache** raised peak concurrency from **32 to 94 active requests** and throughput from **980 to 1,024 tokens/s** on a 768-request burst, using the same **301 MiB KV budget** as the contiguous cache. In separate tests, **15% admission headroom** cut average preemptions from **88 to 32**, and backfilling reduced **head-of-line blocking** and raised burst goodput by **11%**.

## Next steps

1. **HTTPS server.** Serve requests through the continuous-batching engine.
2. **Weight quantization.** Compare FP16 and 4-bit weights.
3. **Prefix caching.** Reuse KV blocks for shared prompt prefixes.
4. **Direct paged attention.** Read KV blocks directly during attention.
