"""Compare prefix caching on and off on the paged serving engine."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, fields
from pathlib import Path

import torch

from benchmarks.bench_batch import Request, benchmark_continuous, poisson_arrivals, requests_from_manifest
from benchmarks.latency import RequestTiming
from llm_engine.cache.paged_kv_cache import BLOCK_SIZE
from llm_engine.config import DEFAULT_MODEL
from llm_engine.model.runner import ModelRunner


def prefix_workloads(runner: ModelRunner, count: int) -> dict[str, list[Request]]:
    """Create prompts that share a document or diverge in the first block."""
    document = (
        "A regional library lends books, tools, and digital media. Its staff records demand and adjusts "
        "opening hours each season. The budget covers staffing, equipment repairs, and new materials. "
        "The library tracks wait times, repeat visits, and accessibility to evaluate changes. "
    ) * 12
    workloads = {}
    for name in ("shared-prefix", "unique-prefix"):
        requests = []
        for index in range(count):
            record = f"Record {index:06d}. "
            if name == "shared-prefix":
                prompt = document + record + "Summarize one tradeoff."
            else:
                prompt = record + document + "Summarize one tradeoff."
            length = len(runner.tokenizer.encode(prompt))
            requests.append(Request(index, prompt, length, 24))
        workloads[name] = poisson_arrivals(requests, 20.0, 42)
    return workloads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, help="Limit the request count per workload.")
    parser.add_argument("--rows", type=int, default=32)
    args = parser.parse_args()
    if args.rows < 1 or (args.requests is not None and args.requests < 1):
        parser.error("--requests and --rows must be positive")

    root = Path(__file__).resolve().parents[1] / "results"
    manifest = json.loads((root / "static-batch" / "workloads.json").read_text(encoding="utf-8"))
    saved = requests_from_manifest(manifest)
    targets = tuple(manifest.get("latency_targets_ms", (500.0, 50.0)))
    runner = ModelRunner.load(DEFAULT_MODEL, cuda_paged_attention=True)
    workloads = prefix_workloads(runner, args.requests or 128)
    workloads["mixed-realtime-poisson"] = saved["mixed-realtime-poisson"][:args.requests]
    dest = root / "prefix-caching"
    dest.mkdir(parents=True, exist_ok=True)
    report = {"model": DEFAULT_MODEL, "dtype": str(runner.config.dtype), "gpu": torch.cuda.get_device_name(), "results": []}
    (dest / "workloads.json").write_text(json.dumps({
        "latency_targets_ms": targets,
        "workloads": {name: [asdict(row) for row in rows] for name, rows in workloads.items()},
    }, indent=2) + "\n", encoding="utf-8")
    with (dest / "request_timings.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, [
            "workload", "prefix_caching", "batch_size", "request_id",
            *(field.name for field in fields(RequestTiming)),
            "ttft_ms", "tpot_ms", "meets_targets",
        ])
        writer.writeheader()
        for prefix_caching in (False, True):
            for name, requests in workloads.items():
                capacity = max(row.prompt_tokens + row.max_tokens - 1 for row in requests)
                blocks = args.rows * ((capacity + BLOCK_SIZE - 1) // BLOCK_SIZE)
                print(f"{name} / prefix caching {prefix_caching} / {len(requests)} requests", flush=True)
                result = benchmark_continuous(
                    runner, requests, args.rows, targets, kv_blocks=blocks, prefix_caching=prefix_caching,
                )
                result.pop("batches", None)
                case = {"workload": name, "prefix_caching": prefix_caching, "batch_size": args.rows}
                if "latency" in result:
                    writer.writerows({**case, **row} for row in result["latency"].pop("requests"))
                    output.flush()
                report["results"].append({
                    **case, "kv_blocks": blocks,
                    "prompt_tokens": sum(row.prompt_tokens for row in requests),
                    **result,
                })
                (dest / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
