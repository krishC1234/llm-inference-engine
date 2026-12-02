# LLM Inference Engine

A vLLM-style engine for serving concurrent LLM requests on one RTX 5070 Ti. The roadmap builds from a single-request baseline to continuous batching, paged KV caching, and streaming HTTP.

From the project root, install the dependencies and launch the interactive CLI:

```sh
python -m pip install -r requirements.txt
python main.py
```

Run the development benchmark separately:

```sh
python -m benchmarks.bench_performance
python -m benchmarks.bench_performance --uncached
```

Each run saves two forward-pass plots, `baseline_metrics.json`, and
`baseline_timings.csv` in a timestamped folder under `results/<name>/`. The name
defaults to `cached` or `baseline` according to the execution path. Git ignores `results/`. The JSON records the run
settings and summary metrics. The
CSV contains raw forward-pass and token timings for a warmed-up request with
synchronized CUDA forward passes.

## Performance

In an initial comparison on one RTX 5070 Ti, TinyLlama 1.1B FP16 processed the
same six-token prompt and generated 2,000 tokens in both runs.

| Metric | Uncached | KV cached |
|---|---:|---:|
| End-to-end latency | 59.55 s | 8.45 s |
| Decode throughput | 33.6 tokens/s | 236.7 tokens/s |
| p95 inter-token latency | 53.86 ms | 4.25 ms |

These measurements come from one run per configuration on separate checkouts.
