# LLM Inference Engine

A single-GPU LLM engine with continuous batching, a paged KV cache, and a streaming HTTPS web UI.

The HTTPS server runs the optimized engine by default. The [benchmark suite](#benchmark) doubles as a playground for comparing earlier implementations, measuring speedups, and testing your own changes.

[Read the project report (PDF)](docs/LLM_Inference_Engine.pdf)

![Krish’s LLM Engine showing a prompt, a generated response, and timing metrics](docs/serving-ui.png)

## Run

Install from the repository root.

```sh
python -m pip install -r requirements.txt
```

Terminal mode runs with `python main.py`.

### Local HTTPS

1. Create a localhost certificate once.

   ```sh
   openssl req -x509 -newkey rsa:2048 -nodes -days 30 \
     -keyout localhost.key -out localhost.pem -subj "/CN=localhost" \
     -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
   ```

2. Start the server, trust the local certificate, and open [Krish’s LLM Engine](https://localhost:8443/).

   ```sh
   python -m llm_engine.api.server --certfile localhost.pem --keyfile localhost.key
   ```

### Public HTTPS

1. Enable Funnel. [Tailscale setup](https://tailscale.com/docs/use-cases/application-testing/share-local-dev-server-with-internet)
2. Run the command below and open the public URL it prints.

   ```sh
   python -m llm_engine.api.server --public
   ```

## Benchmark

### Engine benchmarks

1. Save the workload traces with `python -m benchmarks.bench_batch`.
2. Choose a comparison.

   ```sh
   python -m benchmarks.bench_single_request            # Cached generation
   python -m benchmarks.bench_single_request --uncached # Uncached baseline
   python -m benchmarks.bench_batch --continuous        # Continuous batching
   python -m benchmarks.bench_paged                     # KV cache capacity
   python -m benchmarks.bench_fused_paged_attention     # Fused CUDA vs. PyTorch
   python -m benchmarks.bench_prefix_caching            # Shared prompt prefixes
   ```

Results go in `results/`.

### HTTPS load test

1. Save a workload with `python -m benchmarks.bench_batch`, then start the HTTPS server.
2. Run `python -m benchmarks.load_test --cafile localhost.pem` in a second terminal.

For Funnel, pass its HTTPS address with `--url`. Use `--arrival-rate` for timed traces. Results go in `results/https-load/`.

## Improvements

TinyLlama 1.1B FP16 on an RTX 5070 Ti.

- **KV caching** cut 2,000-token generation from **59.55 s to 8.45 s**. Runtime went from roughly quadratic to nearly linear over the tested range.
- **Packed continuous batching** reached **581 tokens/s** at 10 requests/s, up from **460** with static batching and **160** unbatched. **768/768 requests** met both latency targets, up from **11/768** with static batching and **3/768** unbatched.
- **Paged KV cache** raised peak concurrency from **32 to 94 requests** and throughput from **980 to 1,024 tokens/s** on a 768-request burst with the same **301 MiB KV budget**. In separate tests, **15% admission headroom** cut average preemptions from **88 to 32**, and queue backfilling raised burst goodput by **11%**.
- **Custom CUDA attention** nearly tripled throughput at 50 requests/s. The p95 wait for the first token fell from **27.6 s to 32 ms**.
- **Prefix caching** skipped prefill for **97% of prompt tokens** on the shared-document workload, increasing goodput **10.6×**.
