# LLM Inference Engine

A single-GPU LLM engine with KV caching and continuous batching.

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
python -m benchmarks.bench_batch --continuous      # Continuous batching (run static first)
```

Results go in `results/`.

## Improvements

TinyLlama 1.1B FP16 on an RTX 5070 Ti.

- **KV caching** made measured generation time grow nearly linearly instead of roughly quadratically over the tested range. Generating 2,000 tokens took **8.45 s**, down from **59.55 s** uncached. Attention still reads the growing KV history.
- **Packed continuous batching** reached **581 tokens/s** and met both latency targets for **768/768 requests**. On the same 10 arrivals/s trace, static batching reached **460 tokens/s** and **11/768**, and running one request at a time reached **160 tokens/s** and **3/768**. 

## Next steps

- **Paged attention** allocates KV memory in blocks as requests grow so more sequences can fit in VRAM.
- **Attention kernels** compare direct reads from paged KV blocks in Triton and CUDA C++ against the PyTorch gather path.
- **Quantization** compares FP16 and 4-bit weights for VRAM, speed, and output quality.
