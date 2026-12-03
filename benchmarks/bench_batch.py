"""Benchmark static batching with replayable request workloads."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from benchmarks.latency import RequestClock, RequestTiming
from llm_engine.config import DEFAULT_MODEL
from llm_engine.generation import generate_batched_completions
from llm_engine.model.runner import ModelRunner
from llm_engine.sampling.sampler import SamplingParams


BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384]
TOPICS = ("solar panels", "database indexes", "ocean currents", "urban gardens")
CONTEXT = (
    "Consider how the system starts, what resources it consumes, and what happens "
    "when demand changes. Describe the tradeoffs and give a concrete example. "
)


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_step: int
    prompt: str
    prompt_tokens: int
    max_tokens: int
    arrival_ms: float = 0.0


def build_workload(runner: ModelRunner, count: int, mixed: bool) -> list[Request]:
    """Build a deterministic workload with fixed output budgets."""
    requests = []
    for index in range(count):
        variant = index % len(TOPICS)
        context_repeats = (0, 4, 1, 10)[variant] if mixed else 1
        output_tokens = (16, 64, 32, 128)[variant] if mixed else 64
        prompt = f"Explain {TOPICS[variant]} in plain language. " + CONTEXT * context_repeats
        prompt_tokens = len(runner.tokenizer.encode(prompt))
        if not 0 < prompt_tokens <= runner.config.max_position - output_tokens:
            raise ValueError(f"Request {index} does not fit the model context")
        requests.append(Request(index, 0, prompt, prompt_tokens, output_tokens))
    return requests


def schedule_static_batches(
    requests: list[Request], batch_size: int, clock: RequestClock | None = None
):
    """Admit FIFO requests when the previous fixed batch has finished."""
    start = 0
    step = 0
    while start < len(requests):
        step = max(step, requests[start].arrival_step)
        if clock is not None:
            delay_ms = requests[start].arrival_ms - clock.elapsed_ms()
            if delay_ms > 0:
                time.sleep(delay_ms / 1000)
            now_ms = clock.elapsed_ms()
        end = start + 1
        while end < min(start + batch_size, len(requests)):
            request = requests[end]
            if (clock is None and request.arrival_step > step) or (
                clock is not None and request.arrival_ms > now_ms
            ):
                break
            end += 1
        batch = requests[start:end]
        yield step, batch
        step += max(request.max_tokens for request in batch)
        start = end


def poisson_arrivals(requests: list[Request], mean_interval_ms: float, seed: int) -> list[Request]:
    """Keep the first arrival at zero and sample exponential gaps after it."""
    rng = random.Random(seed)
    arrival_ms = 0.0
    scheduled = []
    for request in requests:
        scheduled.append(replace(request, arrival_ms=arrival_ms))
        arrival_ms += rng.expovariate(1.0) * mean_interval_ms
    return scheduled


def run_benchmark_batch(
    runner: ModelRunner, batch: list[Request], clock: RequestClock | None = None
) -> None:
    """Run a real static batch with a fixed number of output tokens per request."""
    prompts = [request.prompt for request in batch]
    params = [SamplingParams(temperature=0.0, max_tokens=request.max_tokens) for request in batch]
    on_token = None
    if clock is not None:
        admitted_ms = clock.elapsed_ms()
        for request in batch:
            clock.admit(request.request_id, admitted_ms)

        def on_token(row: int) -> None:
            clock.token(batch[row].request_id)

    generate_batched_completions(runner, prompts, params, on_token=on_token)


def benchmark(
    runner: ModelRunner, requests: list[Request], batch_size: int,
    latency_targets_ms: tuple[float, float] | None = None,
) -> dict:
    """Time complete batches and record logical scheduler events."""
    device = runner.device
    realtime = any(request.arrival_ms for request in requests)
    decode_steps = 0
    decode_slots = 0
    prefill_slots = 0
    queue_wait_steps = 0
    batch_results = []
    completed_requests = 0

    try:
        warmup = next(schedule_static_batches(requests, batch_size))[1][:2]
        run_benchmark_batch(runner, warmup)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        clock = None
        if latency_targets_ms is not None:
            clock = RequestClock({request.request_id: request.arrival_ms for request in requests})
        schedule = schedule_static_batches(requests, batch_size, clock)
        for batch_number, (step, batch) in enumerate(schedule, start=1):
            start = time.perf_counter()
            run_benchmark_batch(runner, batch, clock)
            torch.cuda.synchronize(device)
            batch_seconds = time.perf_counter() - start
            if clock is not None:
                for request in batch:
                    clock.complete(request.request_id)
                duration_ms = clock.elapsed_ms()
            completed_requests += len(batch)
            print(
                f"  Batch {batch_number} complete "
                f"({completed_requests}/{len(requests)} requests, {batch_seconds:.2f} s)",
                flush=True,
            )

            # The first output token is sampled during prefill.
            batch_decode_steps = max(request.max_tokens for request in batch) - 1
            decode_steps += batch_decode_steps
            decode_slots += len(batch) * batch_decode_steps
            prefill_slots += len(batch) * max(request.prompt_tokens for request in batch)
            queue_wait_steps += sum(step - request.arrival_step for request in batch)
            batch_results.append({
                "start_step": step,
                "request_ids": [request.request_id for request in batch],
                "elapsed_seconds": batch_seconds,
            })

        output_tokens = sum(request.max_tokens for request in requests)
        elapsed = sum(batch["elapsed_seconds"] for batch in batch_results)
        active_decode_slots = output_tokens - len(requests)
        active_prefill_slots = sum(request.prompt_tokens for request in requests)
        result = {
            "batch_size": batch_size,
            "status": "ok",
            "output_tokens": output_tokens,
            "elapsed_seconds": elapsed,
            "output_tokens_per_second": output_tokens / elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "mean_queue_wait_steps": None if realtime else queue_wait_steps / len(requests),
            "prefill_padding_fraction": 1 - active_prefill_slots / prefill_slots,
            "finished_decode_slot_fraction": (
                1 - active_decode_slots / decode_slots if decode_slots else 0.0
            ),
            "mean_active_decode_rows": active_decode_slots / decode_steps if decode_steps else 0.0,
            "largest_actual_batch": max(len(batch["request_ids"]) for batch in batch_results),
            "batches": batch_results,
        }
        if clock is not None and latency_targets_ms is not None:
            result["latency"] = clock.summarize(*latency_targets_ms, duration_ms)
        return result
    except torch.cuda.OutOfMemoryError:
        return {"batch_size": batch_size, "status": "out_of_memory"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=768)
    parser.add_argument("--arrival-interval-ms", type=float, default=20.0)
    parser.add_argument("--poisson-seed", type=int, default=42)
    parser.add_argument("--ttft-target-ms", type=float, default=500.0)
    parser.add_argument("--tpot-target-ms", type=float, default=50.0)
    args = parser.parse_args(argv)
    if args.requests < max(BATCH_SIZES):
        parser.error(f"--requests must be at least {max(BATCH_SIZES)}")
    targets = (args.ttft_target_ms, args.tpot_target_ms)
    if not all(math.isfinite(value) and value > 0 for value in (*targets, args.arrival_interval_ms)):
        parser.error("Arrival interval and latency targets must be finite and positive")

    project_root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(timezone.utc)
    run_dir = project_root / "results" / "static-batch"
    runner = ModelRunner.load(DEFAULT_MODEL)
    mixed = build_workload(runner, args.requests, mixed=True)
    workloads = {
        "uniform": build_workload(runner, args.requests, mixed=False),
        "mixed": mixed,
        "mixed-realtime": [
            replace(request, arrival_ms=request.request_id * args.arrival_interval_ms)
            for request in mixed
        ],
        "mixed-realtime-poisson": poisson_arrivals(mixed, args.arrival_interval_ms, args.poisson_seed),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    workload_file = run_dir / "workloads.json"
    workload_file.write_text(json.dumps({
        "sampling": {"temperature": 0.0, "stop_token_id": None},
        "arrival_interval_ms": args.arrival_interval_ms,
        "poisson_seed": args.poisson_seed,
        "workloads": {name: [asdict(request) for request in requests] for name, requests in workloads.items()},
    }, indent=2) + "\n", encoding="utf-8")

    report = {
        "scheduler": "static",
        "timestamp_utc": timestamp.isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True,
        ).stdout.strip() or None,
        "dirty": bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=project_root, capture_output=True, text=True,
        ).stdout.strip()),
        "model": DEFAULT_MODEL,
        "model_revision": getattr(runner.model.config, "_commit_hash", None),
        "dtype": str(runner.config.dtype),
        "gpu": torch.cuda.get_device_name(runner.device),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "results": [],
    }
    report_file = run_dir / "static_batch_metrics.json"
    with (
        (run_dir / "batch_trace.csv").open("w", newline="", encoding="utf-8") as batch_file,
        (run_dir / "request_timings.csv").open("w", newline="", encoding="utf-8") as timing_file,
    ):
        batch_trace = csv.DictWriter(
            batch_file, ["workload", "batch_size", "start_step", "request_ids", "elapsed_seconds"]
        )
        request_timings = csv.DictWriter(timing_file, [
            "workload", "batch_size", "request_id", *(field.name for field in fields(RequestTiming)),
            "ttft_ms", "tpot_ms", "meets_targets",
        ])
        batch_trace.writeheader()
        request_timings.writeheader()
        for name, requests in workloads.items():
            for size in BATCH_SIZES:
                print(f"Running {name} with batch size {size}", flush=True)
                result = benchmark(runner, requests, size, targets)
                case = {"workload": name, "batch_size": size}
                batch_trace.writerows(
                    {**case, **batch, "request_ids": " ".join(map(str, batch["request_ids"]))}
                    for batch in result.pop("batches", [])
                )
                if "latency" in result:
                    request_timings.writerows(
                        {**case, **request} for request in result["latency"].pop("requests")
                    )
                batch_file.flush()
                timing_file.flush()
                report["results"].append({"workload": name, **result})
                report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                if result["status"] == "ok":
                    print(f"{name:16} batch={size:3}  {result['output_tokens_per_second']:8.1f} tokens/s")
                    if "latency" in result:
                        goodput = result["latency"]["goodput_requests_per_second"]
                        print(f"  Goodput: {goodput:.2f} requests/s")
                else:
                    torch.cuda.empty_cache()
                    print(f"{name:16} batch={size:3}  CUDA out of memory")
    print(f"Saved workload traces and benchmark results to {run_dir}")


if __name__ == "__main__":
    main()
