"""Measure single-request performance with or without KV caching."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import accumulate, pairwise, zip_longest
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # Render PNGs without a display.
import matplotlib.pyplot as plt

from llm_engine.cache.kv_cache import BatchedKVCache
from llm_engine.config import DEFAULT_MODEL
from llm_engine.model.runner import ModelRunner
from llm_engine.sampling.sampler import Sampler, SamplingParams


BASELINE_PROMPT = "The future of computing is"


def bench_baseline(
    runner: ModelRunner, prompt: str, params: SamplingParams, *, cached: bool = False
) -> dict:
    """Measure a warmed-up request from tokenization through text decoding."""
    if params.max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")

    device = torch.device(runner.device)
    sampler = Sampler()

    warmup_ids = torch.tensor(runner.tokenizer.encode(prompt), device=device)
    if cached:
        warmup_cache = BatchedKVCache(runner.config, 1, len(warmup_ids) + params.max_tokens - 1, device)
        runner.forward_cached(warmup_ids, warmup_cache)
        if params.max_tokens > 1:
            runner.forward_cached(warmup_ids[-1:], warmup_cache)
        del warmup_cache
    else:
        runner.forward(warmup_ids)
    torch.cuda.synchronize(device)
    del warmup_ids
    torch.cuda.reset_peak_memory_stats(device)

    forward_pass_latencies_ms = []
    token_times_since_request_start_ms = []
    request_start = time.perf_counter()
    ids = torch.tensor(runner.tokenizer.encode(prompt), device=device)
    prompt_tokens = len(ids)
    cache = BatchedKVCache(runner.config, 1, prompt_tokens + params.max_tokens - 1, device) if cached else None
    output_ids = []

    for _ in range(params.max_tokens):
        # Finish input preparation before timing the forward pass.
        torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        logits = runner.forward_cached(ids, cache) if cache is not None else runner.forward(ids)
        torch.cuda.synchronize(device)
        forward_pass_latencies_ms.append((time.perf_counter() - start_time) * 1000)
        token = sampler.sample(logits[-1], params)
        if token == params.stop_token_id:
            break
        token_times_since_request_start_ms.append((time.perf_counter() - request_start) * 1000)
        next_ids = torch.tensor([token], device=device)
        if cached:
            output_ids.append(token)
            ids = next_ids
        else:
            ids = torch.cat([ids, next_ids])

    runner.tokenizer.decode(output_ids if cached else ids[prompt_tokens:])
    request_latency_ms = (time.perf_counter() - request_start) * 1000
    inter_token_latency_ms = [
        current - previous
        for previous, current in pairwise(token_times_since_request_start_ms)
    ]
    tpot_ms = None
    itl_p50_ms = None
    itl_p95_ms = None
    if inter_token_latency_ms:
        tpot_ms = sum(inter_token_latency_ms) / len(inter_token_latency_ms)
        itl_p50_ms, itl_p95_ms = map(float, np.percentile(inter_token_latency_ms, [50, 95]))
    prefill_ms = forward_pass_latencies_ms[0]
    forward_time_sec = sum(forward_pass_latencies_ms) / 1000
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": len(token_times_since_request_start_ms),
        "prefill_ms": prefill_ms,
        "prefill_tokens_per_sec": prompt_tokens * 1000 / prefill_ms,
        "ttft_ms": token_times_since_request_start_ms[0] if token_times_since_request_start_ms else None,
        "request_latency_ms": request_latency_ms,
        "tpot_ms": tpot_ms,
        "itl_p50_ms": itl_p50_ms,
        "itl_p95_ms": itl_p95_ms,
        "decode_tokens_per_sec": 1000 / tpot_ms if tpot_ms else None,
        "forward_tokens_per_sec": len(forward_pass_latencies_ms) / forward_time_sec,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "forward_pass_latencies_ms": forward_pass_latencies_ms,
        "token_times_since_request_start_ms": token_times_since_request_start_ms,
    }


def _forward_pass_latencies(result: dict) -> list[float]:
    """Read forward-pass timings from current or previously saved results."""
    if "forward_pass_latencies_ms" in result:
        return result["forward_pass_latencies_ms"]
    return result["per_step_latency_ms"]


def plot_latency(result: dict, out: str = "baseline_latency.png", start_len: int = 0) -> str:
    """Save a PNG of forward-pass latency by sequence length."""
    latencies = _forward_pass_latencies(result)
    x = [start_len + i for i in range(len(latencies))]

    plt.figure(figsize=(8, 5))
    plt.plot(x, latencies, marker=".", linewidth=1)
    plt.xlabel("sequence length (tokens)" if start_len else "decode step")
    plt.ylabel("per-step latency (ms)")
    plt.title("Forward-pass latency")
    plt.grid(True, alpha=0.3)
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"saved plot -> {out}")
    return out


def plot_cumulative_latency(result: dict, out: str = "baseline_cumulative.png",
                            start_len: int = 0) -> str:
    """Save a PNG of cumulative forward-pass time by sequence length."""
    latencies = _forward_pass_latencies(result)
    cumulative_s = [ms / 1000 for ms in accumulate(latencies)]
    x = [start_len + i for i in range(len(latencies))]

    plt.figure(figsize=(8, 5))
    plt.plot(x, cumulative_s, linewidth=1.5)
    plt.xlabel("sequence length (tokens)" if start_len else "decode step")
    plt.ylabel("cumulative time (s)")
    plt.title("Cumulative forward-pass time")
    plt.grid(True, alpha=0.3)
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"saved plot -> {out}")
    return out


def main(argv: list[str] | None = None):
    """Run the fixed workload and save its measurements and plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", help="Folder name under results/ (default: cached or baseline)."
    )
    parser.add_argument("--uncached", action="store_true", help="Run the full-sequence baseline.")
    args = parser.parse_args(argv)
    name = args.name if args.name is not None else ("baseline" if args.uncached else "cached")
    if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
        parser.error("--name must be a single folder name")

    project_root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True
    ).stdout.strip()
    working_tree = subprocess.run(
        ["git", "status", "--porcelain"], cwd=project_root, capture_output=True, text=True
    ).stdout.strip()
    print(f"Loading {DEFAULT_MODEL} ...")
    runner = ModelRunner.load(DEFAULT_MODEL)
    params = SamplingParams(temperature=0.0, max_tokens=2000, stop_token_id=None)
    result = bench_baseline(runner, BASELINE_PROMPT, params, cached=not args.uncached)
    print(f"\nForward-pass throughput: {result['forward_tokens_per_sec']:.1f} tok/s "
          f"over {len(result['forward_pass_latencies_ms'])} steps")
    print(f"Prefill: {result['prefill_ms']:.1f} ms | TTFT: {result['ttft_ms']:.1f} ms | "
          f"End-to-end: {result['request_latency_ms'] / 1000:.2f} s")
    print(f"Decode throughput: {result['decode_tokens_per_sec']:.1f} tok/s | "
          f"p95 inter-token latency: {result['itl_p95_ms']:.1f} ms | "
          f"Peak allocated VRAM: {result['peak_allocated_bytes'] / 2**30:.2f} GiB")

    timestamp = datetime.now(timezone.utc)
    run_dir = project_root / "results" / name / timestamp.strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True)
    metadata = {
        "name": name,
        "kv_cache": not args.uncached,
        "timestamp_utc": timestamp.isoformat(),
        "git_commit": revision or None,
        "git_status": working_tree.splitlines(),
        "model": DEFAULT_MODEL,
        "dtype": str(runner.config.dtype),
        "gpu": torch.cuda.get_device_name(runner.device),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "prompt": BASELINE_PROMPT,
        "sampling": asdict(params),
    }
    timings = {
        "forward_pass_latencies_ms": result["forward_pass_latencies_ms"],
        "token_times_since_request_start_ms": result["token_times_since_request_start_ms"],
    }
    summary = {key: value for key, value in result.items() if key not in timings}
    report = run_dir / "baseline_metrics.json"
    report.write_text(json.dumps({"run": metadata, "metrics": summary}, indent=2) + "\n")
    print(f"Saved metrics to {report}")

    timing_file = run_dir / "baseline_timings.csv"
    with timing_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(timings)
        writer.writerows(zip_longest(*timings.values()))
    print(f"Saved raw timings to {timing_file}")

    prompt_len = result["prompt_tokens"]
    plot_latency(result, out=str(run_dir / "baseline_latency.png"), start_len=prompt_len)
    plot_cumulative_latency(
        result, out=str(run_dir / "baseline_cumulative.png"), start_len=prompt_len
    )


if __name__ == "__main__":
    main()
