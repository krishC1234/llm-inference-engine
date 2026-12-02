# LLM Inference Engine

A vLLM-style engine for serving concurrent LLM requests on one RTX 5070 Ti. The roadmap builds from a single-request baseline to continuous batching, paged KV caching, and streaming HTTP.

From the project root, install the dependencies and launch the interactive CLI:

```sh
python -m pip install -r requirements.txt
python main.py
```

Run the development benchmark separately:

```sh
python -m benchmarks.bench_performance --name baseline
```

Each run saves two forward-pass plots, `baseline_metrics.json`, and
`baseline_timings.csv` in a timestamped folder under `results/<name>/`. The name
defaults to `baseline`. Git ignores `results/`. The JSON records the run
settings and summary metrics. The
CSV contains raw forward-pass and token timings for a warmed-up request with
synchronized CUDA forward passes.

See the [system design and phase roadmap](plans/system-design.md).
