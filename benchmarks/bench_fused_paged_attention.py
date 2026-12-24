"""Benchmark fused CUDA paged attention against PyTorch attention."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, fields
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks.bench_batch import benchmark_continuous, requests_from_manifest
from benchmarks.latency import RequestTiming
from llm_engine.cache.paged_kv_cache import BLOCK_SIZE, PagedKVCache
from llm_engine.config import DEFAULT_MODEL, ModelConfig
from llm_engine.model.paged_attention import launch_fused_paged_attention
from llm_engine.model.runner import ModelRunner


BACKENDS = ("pytorch", "cuda")


def graph_ms(operation, iterations: int = 100) -> float:
    """Time attention on the GPU without Python submission gaps."""
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            operation()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    graph.replay()
    for _ in range(5):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return median(samples)


def time_attention(
    config: ModelConfig, starts: list[int], counts: list[int], *, packed: bool, iterations: int,
) -> dict:
    """Time the PyTorch KV gather and SDPA against direct CUDA reads on the same shuffled pages."""
    ends = [start + count for start, count in zip(starts, counts)]
    blocks = [(end + BLOCK_SIZE - 1) // BLOCK_SIZE for end in ends]
    shuffled = iter(torch.randperm(sum(blocks)).tolist())
    tables = [[next(shuffled) for _ in range(count)] for count in blocks]
    page_width = max(blocks)
    pages = torch.tensor(
        [table + [0] * (page_width - len(table)) for table in tables], dtype=torch.int32, device="cuda",
    )
    metadata = torch.tensor(
        [(row, position + 1) for row, (start, end) in enumerate(zip(starts, ends))
         for position in range(start, end)],
        dtype=torch.int32, device="cuda",
    )
    batch, width = len(counts), max(ends)
    positions = torch.arange(width, device="cuda")
    slots = pages[:, positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE
    pool = torch.randn(
        (2, sum(blocks) * BLOCK_SIZE, config.n_kv_heads, config.head_dim), dtype=config.dtype, device="cuda",
    )
    keys, values = pool.unbind()
    queries = torch.randn((sum(counts), config.n_heads, 1, config.head_dim), dtype=config.dtype, device="cuda")
    scale = config.head_dim ** -0.5
    gqa = config.n_heads != config.n_kv_heads

    if packed:
        row_slots = [row[:end] for row, end in zip(slots, ends)]
        row_queries = [chunk.transpose(0, 1).unsqueeze(0) for chunk in queries.squeeze(2).split(counts)]

        def pytorch(dtype=config.dtype):
            outputs = []
            for query, indices in zip(row_queries, row_slots):
                history = pool.index_select(1, indices)
                row_keys, row_values = history.transpose(1, 2).unsqueeze(1).unbind()
                outputs.append(F.scaled_dot_product_attention(
                    query.to(dtype), row_keys.to(dtype), row_values.to(dtype),
                    is_causal=query.shape[2] > 1, scale=scale, enable_gqa=gqa,
                ))
            return torch.cat(outputs, dim=2)[0].transpose(0, 1).unsqueeze(2)
    else:
        limits = metadata[:, 1].reshape(batch, counts[0], 1)
        mask = (positions < limits).unsqueeze(1)
        indices = slots.masked_fill(positions >= limits[:, -1], 0).flatten()
        query = queries.reshape(batch, counts[0], config.n_heads, config.head_dim).transpose(1, 2)

        def pytorch(dtype=config.dtype):
            history = pool.index_select(1, indices).unflatten(1, (batch, width))
            gathered_keys, gathered_values = history.transpose(2, 3).unbind()
            output = F.scaled_dot_product_attention(
                query.to(dtype), gathered_keys.to(dtype), gathered_values.to(dtype),
                attn_mask=mask, scale=scale, enable_gqa=gqa,
            )
            return output.transpose(1, 2).reshape_as(queries)

    def fused():
        return launch_fused_paged_attention(queries, keys, values, pages, BLOCK_SIZE, scale, metadata=metadata)

    expected = pytorch(torch.float32).to(config.dtype)
    actual = fused()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    pytorch_ms = graph_ms(pytorch, iterations)
    cuda_ms = graph_ms(fused, iterations)
    return {
        "pytorch_us": pytorch_ms * 1000, "cuda_us": cuda_ms * 1000,
        "speedup": pytorch_ms / cuda_ms, "max_abs_error": (actual - expected).abs().max().item(),
    }


@torch.inference_mode()
def attention_cases(config: ModelConfig) -> list[dict]:
    """Sweep decode batch sizes and context lengths."""
    results = []
    for batch in (1, 8, 32, 64):
        for width in (64, 256, 1024, 2048):
            starts = [width - row % 7 * (width // 12) - 1 for row in range(batch)]
            timing = time_attention(config, starts, [1] * batch, packed=False, iterations=100)
            results.append({"rows": batch, "max_context_tokens": width, **timing})
            print(f"Decode attention {batch:2d} rows x {width:4d} tokens  {timing['speedup']:.2f}x CUDA speedup", flush=True)
    return results


def time_forward(
    runner: ModelRunner, prompts: list[list[int]], starts: list[int], counts: list[int], *, packed: bool,
) -> dict:
    """Time the same forward on both backends, rewinding each row after every sample."""
    rows = list(range(len(prompts)))
    ends = [start + count for start, count in zip(starts, counts)]
    blocks = sum((end + BLOCK_SIZE - 1) // BLOCK_SIZE for end in ends)
    cache = PagedKVCache(runner.config, len(rows), max(ends), runner.device, blocks)
    inputs = prompts.copy()
    decode_rows = [row for row in rows if starts[row]]
    if decode_rows:
        runner.cuda_paged_attention = True
        history = torch.tensor([token for row in decode_rows for token in prompts[row]])
        lengths = [starts[row] for row in decode_rows]
        logits = runner.forward_packed(history, cache, lengths, cache_rows=decode_rows)
        for row, token in zip(decode_rows, logits.argmax(-1).tolist()):
            inputs[row] = [token]

    if packed:
        ids = torch.tensor([token for tokens in inputs for token in tokens])
        forward = runner.forward_packed
    else:
        ids = torch.tensor(inputs)
        forward = runner.forward_batched

    def measure(backend: str):
        runner.cuda_paged_attention = backend == "cuda"
        torch.cuda.synchronize(runner.device)
        start = perf_counter()
        logits = forward(ids, cache, counts, cache_rows=rows)
        torch.cuda.synchronize(runner.device)
        elapsed_ms = (perf_counter() - start) * 1000
        for row, length in enumerate(starts):
            cache.truncate(row, length)
        return elapsed_ms, logits

    for _ in range(3):
        for backend in BACKENDS:
            measure(backend)
    samples = {backend: [] for backend in BACKENDS}
    outputs = {}
    for _ in range(6):
        for backend in (*BACKENDS, *reversed(BACKENDS)):
            elapsed_ms, outputs[backend] = measure(backend)
            samples[backend].append(elapsed_ms)

    reference, candidate = outputs["pytorch"], outputs["cuda"]
    torch.testing.assert_close(candidate, reference, rtol=0.015, atol=0.09)
    matches = (candidate.argmax(-1) == reference.argmax(-1)).sum().item()
    pytorch_ms, cuda_ms = (median(samples[backend]) for backend in BACKENDS)
    return {
        "pytorch_ms": pytorch_ms, "cuda_ms": cuda_ms, "speedup": pytorch_ms / cuda_ms,
        "greedy_ids_matching": matches, "greedy_ids_checked": len(rows),
        "pytorch_samples_ms": samples["pytorch"], "cuda_samples_ms": samples["cuda"],
    }


@torch.inference_mode()
def phase_cases(runner: ModelRunner, prompts: list[list[int]], source: str) -> list[dict]:
    """Compare isolated attention and full model forwards for each scheduling pattern."""
    batch = len(prompts)
    uniform = [runner.tokenizer.encode(f"Record {row}. " + source * 2)[:256] for row in range(batch)]
    if any(len(tokens) < 256 for tokens in uniform):
        raise ValueError("The mixed trace needs a longer source prompt for 256-token prefill")
    lengths = list(map(len, prompts))
    cases = [
        ("Uniform prefill, 256 tokens", uniform, [0] * batch),
        ("Decode", prompts, lengths),
    ]
    if batch > 1:
        mixed = lengths.copy()
        mixed[1] = 0
        cases.append((f"Mixed, 1 prefill + {batch - 1} decode", prompts, mixed))

    results = []
    for name, tokens, starts in cases:
        counts = [1 if start else len(prompt) for start, prompt in zip(starts, tokens)]
        if sum(counts) > 65535:
            print(f"Skipping {name}: exceeds the CUDA grid limit of 65,535 queries", flush=True)
            continue
        prefill = starts.count(0)
        packed = 0 < prefill < batch
        attention = time_attention(runner.config, starts, counts, packed=packed, iterations=20)
        forward = time_forward(runner, tokens, starts, counts, packed=packed)
        results.append({
            "case": name, "pytorch_layout": "packed" if packed else "batched",
            "prefill_requests": prefill, "decode_requests": batch - prefill,
            "query_tokens": sum(counts), "maximum_history_tokens": max(a + b for a, b in zip(starts, counts)),
            "input_token_counts": counts, "cached_token_counts": starts,
            "attention": attention, "forward": forward,
        })
        print(
            f"{name}: attention {attention['speedup']:.2f}x, forward {forward['speedup']:.2f}x, "
            f"greedy IDs {forward['greedy_ids_matching']}/{batch}", flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--requests", type=int, help="Use the first N requests of every saved trace.")
    args = parser.parse_args()
    if args.rows < 1 or (args.requests is not None and args.requests < args.rows):
        parser.error("--rows must be positive and --requests must cover at least that many rows")

    root = Path(__file__).resolve().parents[1]
    source = root / "results" / "static-batch" / "workloads.json"
    if not source.is_file():
        parser.error("Run python -m benchmarks.bench_batch first to save workloads")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    saved = requests_from_manifest(manifest)
    workloads = {name: requests[:args.requests] for name, requests in saved.items()}
    targets = tuple(manifest.get("latency_targets_ms", (500.0, 50.0)))
    runner = ModelRunner.load(DEFAULT_MODEL)
    torch.manual_seed(42)
    report = {
        "gpu": torch.cuda.get_device_name(), "model": DEFAULT_MODEL, "rows": args.rows,
        "dtype": str(runner.config.dtype), "pytorch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "block_size": BLOCK_SIZE, "latency_targets_ms": targets,
        "serving": [],
    }
    report["attention"] = attention_cases(runner.config)
    prompts = [runner.tokenizer.encode(request.prompt) for request in workloads["mixed"][:args.rows]]
    source_prompt = max(saved["mixed"], key=lambda request: request.prompt_tokens).prompt
    torch.manual_seed(42)
    report["phases"] = phase_cases(runner, prompts, source_prompt)

    destination = root / "results" / "paged-attention"
    destination.mkdir(parents=True, exist_ok=True)
    manifest["workloads"] = {name: [asdict(request) for request in requests] for name, requests in workloads.items()}
    manifest["latency_targets_ms"] = targets
    (destination / "workloads.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    metrics = destination / "metrics.json"
    metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (
        (destination / "batch_trace.csv").open("w", newline="", encoding="utf-8") as trace_file,
        (destination / "request_timings.csv").open("w", newline="", encoding="utf-8") as timings_file,
    ):
        dimensions = ["workload", "backend", "batch_size"]
        trace = csv.DictWriter(trace_file, dimensions + ["start_step", "actual_batch_size", "elapsed_seconds"])
        timings = csv.DictWriter(timings_file, dimensions + [
            "request_id", *(field.name for field in fields(RequestTiming)), "ttft_ms", "tpot_ms", "meets_targets",
        ])
        trace.writeheader()
        timings.writeheader()
        for index, (name, requests) in enumerate(workloads.items()):
            capacity = max(request.prompt_tokens + request.max_tokens - 1 for request in requests)
            blocks = args.rows * ((capacity + BLOCK_SIZE - 1) // BLOCK_SIZE)
            for backend in (BACKENDS if index % 2 == 0 else reversed(BACKENDS)):
                print(f"{name} / {backend} / {len(requests)} requests", flush=True)
                runner.cuda_paged_attention = backend == "cuda"
                result = benchmark_continuous(runner, requests, args.rows, targets, kv_blocks=blocks)
                case = {"workload": name, "backend": backend, "batch_size": args.rows}
                trace.writerows({**case, **step} for step in result.pop("batches", []))
                if "latency" in result:
                    timings.writerows({**case, **row} for row in result["latency"].pop("requests"))
                trace_file.flush()
                timings_file.flush()
                report["serving"].append({**case, "requests": len(requests), "kv_blocks": blocks, **result})
                metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
