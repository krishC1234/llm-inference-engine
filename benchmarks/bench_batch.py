"""Benchmark static and continuous batching with replayable request workloads."""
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
from llm_engine.cache.paged_kv_cache import PagedKVCache
from llm_engine.config import DEFAULT_MODEL
from llm_engine.core.engine import ContinuousBatchEngine
from llm_engine.core.request import Request as EngineRequest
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
    prompt: str
    prompt_tokens: int
    max_tokens: int
    arrival_ms: float = 0.0


def requests_from_manifest(manifest: dict) -> dict[str, list[Request]]:
    """Read saved workloads, including traces with the legacy arrival_step field."""
    return {
        name: [Request(**{key: value for key, value in row.items() if key != "arrival_step"}) for row in rows]
        for name, rows in manifest["workloads"].items()
    }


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
        requests.append(Request(index, prompt, prompt_tokens, output_tokens))
    return requests


def schedule_static_batches(
    requests: list[Request], batch_size: int, clock: RequestClock | None = None
):
    """Admit FIFO requests when the previous fixed batch has finished."""
    start = 0
    step = 0
    while start < len(requests):
        end = min(start + batch_size, len(requests))
        if clock is not None:
            delay_ms = requests[start].arrival_ms - clock.elapsed_ms()
            if delay_ms > 0:
                time.sleep(delay_ms / 1000)
            now_ms = clock.elapsed_ms()
            limit = end
            end = start + 1
            while end < limit and requests[end].arrival_ms <= now_ms:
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
    decode_steps = 0
    decode_slots = 0
    prefill_slots = 0
    batch_results = []
    completed_requests = 0

    try:
        run_benchmark_batch(runner, requests[:min(batch_size, 2)])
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
            batch_results.append({
                "start_step": step,
                "actual_batch_size": len(batch),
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
            "prefill_padding_fraction": 1 - active_prefill_slots / prefill_slots,
            "finished_decode_slot_fraction": (
                1 - active_decode_slots / decode_slots if decode_slots else 0.0
            ),
            "mean_active_decode_rows": active_decode_slots / decode_steps if decode_steps else 0.0,
            "largest_actual_batch": max(batch["actual_batch_size"] for batch in batch_results),
            "batches": batch_results,
        }
        if clock is not None and latency_targets_ms is not None:
            result["latency"] = clock.summarize(*latency_targets_ms, duration_ms)
        return result
    except torch.cuda.OutOfMemoryError:
        return {"batch_size": batch_size, "status": "out_of_memory"}


def benchmark_continuous(
    runner: ModelRunner, requests: list[Request], batch_size: int,
    latency_targets_ms: tuple[float, float], *, kv_blocks: int | None = None, measure_cache: bool = False,
    prefix_caching: bool = False,
) -> dict:
    """Replay wall-clock arrivals and time the continuous engine one step at a time."""
    capacity = max(request.prompt_tokens + request.max_tokens - 1 for request in requests)
    device = runner.device

    def submit(engine: ContinuousBatchEngine, request: Request) -> None:
        engine.submit(EngineRequest(
            request.request_id,
            tuple(runner.tokenizer.encode(request.prompt)),
            SamplingParams(temperature=0.0, max_tokens=request.max_tokens),
        ))

    try:
        warmup = ContinuousBatchEngine(
            runner, min(batch_size, 2), capacity, kv_blocks=kv_blocks, prefix_caching=prefix_caching,
        )
        for request in requests[:warmup.cache.batch_size]:
            submit(warmup, replace(request, max_tokens=min(request.max_tokens, 2)))
        while warmup.has_work:
            warmup.step()
        torch.cuda.synchronize(device)
        del warmup
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        clock = RequestClock({request.request_id: request.arrival_ms for request in requests})
        allocation_start = time.perf_counter()
        engine = ContinuousBatchEngine(
            runner, batch_size, capacity, kv_blocks=kv_blocks, prefix_caching=prefix_caching,
        )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - allocation_start
        trace = []
        used_positions = assigned_positions = 0
        next_request = completed = decode_steps = decode_rows = 0
        preemptions = recomputed_tokens = cached_prompt_tokens = 0

        while next_request < len(requests) or engine.has_work:
            now = clock.elapsed_ms()
            if not engine.has_work and next_request < len(requests):
                delay = requests[next_request].arrival_ms - now
                if delay > 0:
                    time.sleep(delay / 1000)
                    continue
            start = time.perf_counter()
            while next_request < len(requests) and requests[next_request].arrival_ms <= now:
                submit(engine, requests[next_request])
                next_request += 1
            step = engine.step(
                on_admit=lambda request_id: clock.admit(request_id, clock.elapsed_ms()),
                on_token=clock.token,
            )
            for tokens in step.completed.values():
                runner.tokenizer.decode(tokens)
            torch.cuda.synchronize(device)
            for request_id in step.completed:
                clock.complete(request_id)
            seconds = time.perf_counter() - start
            duration_ms = clock.elapsed_ms()
            elapsed += seconds
            if measure_cache:
                if isinstance(engine.cache, PagedKVCache):
                    used_positions += engine.cache.populated_tokens()
                    assigned_positions += engine.cache.assigned_tokens
                else:
                    lengths = engine.cache.lengths
                    used_positions += sum(lengths)
                    assigned_positions += sum(length > 0 for length in lengths) * capacity
            previous_completed = completed
            completed += len(step.completed)
            if step.decode_count:
                decode_steps += 1
                decode_rows += step.decode_count
            preemptions += step.preemptions
            recomputed_tokens += step.recomputed_tokens
            cached_prompt_tokens += step.cached_prompt_tokens
            trace.append({
                "start_step": len(trace),
                "actual_batch_size": step.actual_batch_size,
                "elapsed_seconds": seconds,
            })
            if completed == len(requests) or completed // 32 > previous_completed // 32:
                print(f"  {completed}/{len(requests)} requests complete", flush=True)

        output_tokens = sum(request.output_tokens for request in clock.requests.values())
        result = {
            "batch_size": batch_size,
            "status": "ok",
            "output_tokens": output_tokens,
            "elapsed_seconds": elapsed,
            "output_tokens_per_second": output_tokens / elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "mean_active_decode_rows": decode_rows / decode_steps if decode_steps else 0.0,
            "largest_actual_batch": max(step["actual_batch_size"] for step in trace),
            "batches": trace,
            "latency": clock.summarize(*latency_targets_ms, duration_ms),
        }
        if measure_cache:
            result["kv_cache"] = {
                "storage_bytes": engine.cache.size_bytes,
                "mean_used_positions": used_positions / len(trace),
                "mean_unused_assigned_positions": (assigned_positions - used_positions) / len(trace),
            }
        if kv_blocks is not None:
            result["preemptions"] = preemptions
            result["recomputed_tokens"] = recomputed_tokens
        if prefix_caching:
            result["cached_prompt_tokens"] = cached_prompt_tokens
        return result
    except torch.cuda.OutOfMemoryError:
        return {"batch_size": batch_size, "status": "out_of_memory"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--continuous", action="store_true",
        help="Replay the saved static workloads with continuous batching.",
    )
    parser.add_argument("--requests", type=int)
    parser.add_argument("--arrival-interval-ms", type=float)
    parser.add_argument("--poisson-seed", type=int)
    parser.add_argument("--ttft-target-ms", type=float)
    parser.add_argument("--tpot-target-ms", type=float)
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    results_dir = project_root / "results"
    static_dir = results_dir / "static-batch"
    scheduler = "continuous" if args.continuous else "static"
    defaults = (500.0, 50.0)
    if args.continuous:
        if any(value is not None for value in (args.requests, args.arrival_interval_ms, args.poisson_seed)):
            parser.error("Run the static benchmark first to change the saved workload")
        workload_path = static_dir / "workloads.json"
        if not workload_path.is_file():
            parser.error("Run python -m benchmarks.bench_batch first to save a workload")
        workload_data = json.loads(workload_path.read_text(encoding="utf-8"))
        workloads = requests_from_manifest(workload_data)
        defaults = tuple(workload_data.get("latency_targets_ms", defaults))

    count = args.requests if args.requests is not None else 768
    interval = args.arrival_interval_ms if args.arrival_interval_ms is not None else 20.0
    seed = args.poisson_seed if args.poisson_seed is not None else 42
    if not args.continuous and count < max(BATCH_SIZES):
        parser.error(f"--requests must be at least {max(BATCH_SIZES)}")
    targets = tuple(
        value if value is not None else default
        for value, default in zip((args.ttft_target_ms, args.tpot_target_ms), defaults)
    )
    if not all(math.isfinite(value) and value > 0 for value in (*targets, interval)):
        parser.error("Arrival interval and latency targets must be finite and positive")

    timestamp = datetime.now(timezone.utc)
    run_dir = results_dir / f"{scheduler}-batch"
    runner = ModelRunner.load(DEFAULT_MODEL)
    if not args.continuous:
        mixed = build_workload(runner, count, mixed=True)
        workloads = {
            "uniform": build_workload(runner, count, mixed=False),
            "mixed": mixed,
            "mixed-realtime": [
                replace(request, arrival_ms=request.request_id * interval) for request in mixed
            ],
            "mixed-realtime-poisson": poisson_arrivals(mixed, interval, seed),
        }
        workload_data = {
            "sampling": {"temperature": 0.0, "stop_token_id": None},
            "arrival_interval_ms": interval,
            "poisson_seed": seed,
            "workloads": {name: [asdict(request) for request in requests] for name, requests in workloads.items()},
        }
    run_dir.mkdir(parents=True, exist_ok=True)
    workload_file = run_dir / "workloads.json"
    workload_data["latency_targets_ms"] = targets
    workload_file.write_text(json.dumps(workload_data, indent=2) + "\n", encoding="utf-8")

    report = {
        "scheduler": scheduler,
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
    report_file = run_dir / f"{scheduler}_batch_metrics.json"
    if args.continuous:
        report["prefill_decode_layout"] = "packed"
    run_case = benchmark_continuous if args.continuous else benchmark
    with (
        (run_dir / "batch_trace.csv").open("w", newline="", encoding="utf-8") as batch_file,
        (run_dir / "request_timings.csv").open("w", newline="", encoding="utf-8") as timing_file,
    ):
        batch_trace = csv.DictWriter(
            batch_file, ["workload", "batch_size", "start_step", "actual_batch_size", "elapsed_seconds"]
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
                result = run_case(runner, requests, size, targets)
                case = {"workload": name, "batch_size": size}
                batch_trace.writerows({**case, **batch} for batch in result.pop("batches", []))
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
