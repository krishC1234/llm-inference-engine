# LLM Inference Engine

A single-GPU LLM engine with KV caching and static batching.

## Run

```sh
python -m pip install -r requirements.txt
python main.py
```

## Benchmark

```sh
python -m benchmarks.bench_performance             # KV cache
python -m benchmarks.bench_performance --uncached  # Uncached baseline
python -m benchmarks.bench_batch                   # Static batching
```

Results go in `results/`. The batch sweep overwrites its summaries and replay traces in `results/static-batch/`.

## Improvements

TinyLlama 1.1B FP16 on an RTX 5070 Ti.

- **KV caching** made measured generation time grow nearly linearly instead of roughly quadratically over the tested range. Generating 2,000 tokens took **8.45 s**, down from **59.55 s** uncached. Attention still reads the growing KV history.
- **Static batching** raised throughput from **169 to 529 tokens/s** when the cap went from 1 to 32. The same 768-request Poisson workload finished in **87 s instead of 273 s**.

## Next steps

- **Continuous batching** admits queued requests as slots free up. At cap 32, static batching got the first token to only **7 of 768** requests within 500 ms. Replay the same workload to measure queue wait and goodput.
- **Paged attention** allocates KV memory in blocks as requests grow so more sequences can fit in VRAM.
- **Attention kernels** compare direct reads from paged KV blocks in Triton and CUDA C++ against the PyTorch gather path.
- **Quantization** compares FP16 and 4-bit weights for VRAM, speed, and output quality.
