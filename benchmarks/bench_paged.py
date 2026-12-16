"""Compare contiguous and paged KV caches under a common storage budget."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.bench_batch import benchmark_continuous, requests_from_manifest
from benchmarks.latency import RequestTiming
from llm_engine.cache.kv_cache import BatchedKVCache
from llm_engine.cache.paged_kv_cache import BLOCK_SIZE, PagedKVCache
from llm_engine.config import DEFAULT_MODEL
from llm_engine.core.engine import PAGED_KV_HEADROOM_PCT
from llm_engine.model.runner import ModelRunner


@torch.no_grad()
def time_attention(runner: ModelRunner, lengths: list[int], capacity: int, blocks: int) -> dict:
    """Time KV reads and read-plus-attention for identical decode shapes."""
    config, device = runner.config, runner.device
    rows = list(range(len(lengths)))
    width = max(lengths)
    queries = torch.zeros((len(rows), config.n_heads, 1, config.head_dim), device=device, dtype=config.dtype)
    mask = torch.arange(width, device=device) < torch.tensor(lengths, device=device).view(-1, 1, 1, 1)

    def elapsed_ms(operation) -> float:
        for _ in range(10):
            operation()
        start = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            operation()
        finish.record()
        finish.synchronize()
        return start.elapsed_time(finish) / 50

    result = {}
    for layout in ("contiguous", "paged"):
        if layout == "paged":
            cache = PagedKVCache(config, len(rows), capacity, device, blocks)
            selection = cache.prepare(rows, lengths, width=width)
        else:
            cache = BatchedKVCache(config, len(rows), capacity, device)
            selection = torch.tensor(rows, device=device)

        def read_kv():
            return cache.get_batch(0, rows=selection, history_length=width)

        def attend():
            keys, values = read_kv()
            return F.scaled_dot_product_attention(
                queries, keys, values, attn_mask=mask, enable_gqa=config.n_heads != config.n_kv_heads,
            )

        result[layout] = {"kv_read_ms": elapsed_ms(read_kv), "kv_read_and_attention_ms": elapsed_ms(attend)}
    return {"batch_size": len(rows), "history_lengths": lengths, "results": result}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32, help="Contiguous cache rows used to set the KV budget.")
    args = parser.parse_args(argv)
    if args.rows < 1:
        parser.error("--rows must be positive")
    root = Path(__file__).resolve().parents[1]
    source = root / "results" / "static-batch" / "workloads.json"
    if not source.is_file():
        parser.error("Run python -m benchmarks.bench_batch first to save a workload")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    workloads = requests_from_manifest(manifest)
    targets = tuple(manifest.get("latency_targets_ms", (500.0, 50.0)))
    runner = ModelRunner.load(DEFAULT_MODEL)
    destination = root / "results" / "paged-kv"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "workloads.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = {
        "model": DEFAULT_MODEL, "gpu": torch.cuda.get_device_name(runner.device),
        "dtype": str(runner.config.dtype), "workload_source": str(source.relative_to(root)),
        "block_size": BLOCK_SIZE, "paged_headroom_pct": PAGED_KV_HEADROOM_PCT,
        "latency_targets_ms": targets, "results": [], "matched_attention": {},
    }
    report_path = destination / "metrics.json"
    with (
        (destination / "batch_trace.csv").open("w", newline="", encoding="utf-8") as trace_file,
        (destination / "request_timings.csv").open("w", newline="", encoding="utf-8") as timings_file,
    ):
        dimensions = ["workload", "cache_layout", "batch_size"]
        trace = csv.DictWriter(trace_file, dimensions + ["start_step", "actual_batch_size", "elapsed_seconds"])
        timings = csv.DictWriter(timings_file, dimensions + [
            "request_id", *(field.name for field in fields(RequestTiming)), "ttft_ms", "tpot_ms", "meets_targets",
        ])
        trace.writeheader()
        timings.writeheader()
        for name, requests in workloads.items():
            capacity = max(request.prompt_tokens + request.max_tokens - 1 for request in requests)
            budget = args.rows * capacity
            blocks = budget // BLOCK_SIZE
            if blocks * BLOCK_SIZE < capacity:
                parser.error(f"The KV budget for {name} cannot hold its largest request. Increase --rows.")
            prompt_blocks = (min(request.prompt_tokens for request in requests) + BLOCK_SIZE - 1) // BLOCK_SIZE
            paged_rows = min(len(requests), blocks // prompt_blocks)
            for layout, rows, kv_blocks in (("contiguous", args.rows, None), ("paged", paged_rows, blocks)):
                print(f"{name} {layout} with up to {rows} active requests", flush=True)
                result = benchmark_continuous(
                    runner, requests, rows, targets, kv_blocks=kv_blocks, measure_cache=True,
                )
                case = {"workload": name, "cache_layout": layout, "batch_size": rows}
                trace.writerows({**case, **step} for step in result.pop("batches", []))
                if "latency" in result:
                    timings.writerows({**case, **row} for row in result["latency"].pop("requests"))
                    print(f"  {result['output_tokens_per_second']:.0f} tokens/s, "
                          f"peak batch {result['largest_actual_batch']}, "
                          f"goodput {result['latency']['goodput_requests_per_second']:.2f} requests/s", flush=True)
                else:
                    print(f"  {result['status']}", flush=True)
                trace_file.flush()
                timings_file.flush()
                report["results"].append({**case, "kv_budget_positions": budget, **result})
                report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report["matched_attention"][name] = time_attention(
                runner, [r.prompt_tokens for r in requests[:args.rows]], capacity, blocks,
            )
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {destination}")


if __name__ == "__main__":
    main()
