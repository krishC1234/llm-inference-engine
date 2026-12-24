"""Replay a saved workload against the HTTPS streaming endpoint."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import ssl
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx
import numpy as np

from benchmarks.bench_batch import Request, requests_from_manifest
from llm_engine.api.protocol import GenerateResponse


@dataclass
class RequestTiming:
    request_id: int
    arrival_ms: float
    dispatch_delay_ms: float
    status: str = "ok"
    error: str | None = None
    output_tokens: int = 0
    client_ttft_ms: float | None = None
    client_tpot_ms: float | None = None
    client_total_ms: float | None = None
    server_ttft_ms: float | None = None
    server_tpot_ms: float | None = None
    server_total_ms: float | None = None
    meets_targets: bool = False


async def send_request(
    client: httpx.AsyncClient, request: Request, start: float, timeout: float,
) -> RequestTiming:
    """Time the first visible text and final SSE event for one request."""
    deadline = start + request.arrival_ms / 1000
    await asyncio.sleep(max(0.0, deadline - perf_counter()))
    request_started_at = perf_counter()
    timing = RequestTiming(request.request_id, request.arrival_ms, (request_started_at - deadline) * 1000)
    try:
        async with asyncio.timeout(timeout), client.stream(
            "POST", "/generate",
            json={"prompt": request.prompt, "max_tokens": request.max_tokens, "do_sample": False},
        ) as response:
            response.raise_for_status()
            if response.headers.get("content-type", "").split(";", 1)[0] != "text/event-stream":
                raise ValueError("Expected a text/event-stream response")
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                received_ms = (perf_counter() - request_started_at) * 1000
                event = json.loads(line[6:])
                if not isinstance(event, dict):
                    raise ValueError("Expected an SSE event object")
                if event.get("error"):
                    raise ValueError(event["error"])
                text = event.get("text", event.get("delta"))
                if timing.client_ttft_ms is None and isinstance(text, str) and text.strip():
                    timing.client_ttft_ms = received_ms
                if event.get("done"):
                    final = GenerateResponse(**event)
                    timing.output_tokens = final.output_tokens
                    timing.client_total_ms = received_ms
                    if final.output_tokens > 1 and timing.client_ttft_ms is not None:
                        timing.client_tpot_ms = (received_ms - timing.client_ttft_ms) / (final.output_tokens - 1)
                    timing.server_ttft_ms = final.ttft_ms
                    timing.server_tpot_ms = final.tpot_ms
                    timing.server_total_ms = final.total_ms
                    return timing
            raise ValueError("Stream closed before the final event")
    except httpx.HTTPStatusError as error:
        timing.status, timing.error = f"http_{error.response.status_code}", str(error)
    except (TimeoutError, httpx.TimeoutException):
        timing.status, timing.error = "timeout", f"Request exceeded {timeout:g} seconds"
    except (httpx.HTTPError, ValueError) as error:
        timing.status, timing.error = "stream_error", str(error)
    timing.client_total_ms = (perf_counter() - request_started_at) * 1000
    return timing


async def replay(
    requests: list[Request], url: str, cafile: str | None, timeout: float,
) -> tuple[list[RequestTiming], float]:
    """Warm the endpoint, then dispatch requests at their saved arrival times."""
    tls = ssl.create_default_context(cafile=cafile)
    async with httpx.AsyncClient(
        base_url=url, verify=tls, trust_env=False, timeout=None,
        headers={"Accept": "text/event-stream"},
        limits=httpx.Limits(max_connections=None),
    ) as client:
        warmup = replace(requests[0], arrival_ms=0, max_tokens=min(requests[0].max_tokens, 2))
        outcome = await send_request(client, warmup, perf_counter(), timeout)
        if outcome.status != "ok":
            raise RuntimeError(f"Warmup failed ({outcome.status}): {outcome.error}")
        print(f"Replaying {len(requests)} requests against {url}", flush=True)
        start = perf_counter()
        timings = await asyncio.gather(*(send_request(client, row, start, timeout) for row in requests))
        return timings, perf_counter() - start


def summarize(timings: list[RequestTiming], elapsed: float, targets: tuple[float, float]) -> dict:
    """Summarize client performance and the timings returned by the server."""
    completed = [row for row in timings if row.status == "ok"]
    ttft_target, tpot_target = targets
    for row in completed:
        row.meets_targets = (
            row.output_tokens > 0 and row.client_ttft_ms is not None and row.client_ttft_ms <= ttft_target
            and (row.client_tpot_ms is None or row.client_tpot_ms <= tpot_target)
        )
    good = sum(row.meets_targets for row in completed)
    tokens = sum(row.output_tokens for row in completed)
    percentiles = {}
    for field in (
        "client_ttft_ms", "client_tpot_ms", "client_total_ms",
        "server_ttft_ms", "server_tpot_ms", "server_total_ms", "dispatch_delay_ms",
    ):
        values = [value for row in completed if (value := getattr(row, field)) is not None]
        percentiles[f"p95_{field}"] = float(np.percentile(values, 95)) if values else None
    return {
        "requests": len(timings), "completed": len(completed),
        "statuses": dict(Counter(row.status for row in timings)),
        "elapsed_seconds": elapsed, "output_tokens": tokens, "output_tokens_per_second": tokens / elapsed,
        "ttft_target_ms": ttft_target, "tpot_target_ms": tpot_target,
        "requests_meeting_targets": good, "goodput_requests_per_second": good / elapsed,
        **percentiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="https://localhost:8443", help="Base HTTPS URL of the running app.")
    parser.add_argument("--cafile", help="PEM certificate to trust for local HTTPS.")
    parser.add_argument(
        "--workload", default="mixed-realtime-poisson",
        choices=("uniform", "mixed", "mixed-realtime", "mixed-realtime-poisson"),
    )
    parser.add_argument("--requests", type=int, help="Use the first N requests of the saved workload.")
    parser.add_argument("--arrival-rate", type=float, help="Rescale a timed trace to this nominal rate in requests/s.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request deadline in seconds.")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme != "https" or not url.hostname or url.path not in ("", "/") or url.query or url.fragment:
        parser.error("--url must be a base HTTPS URL")
    if args.requests is not None and args.requests < 1:
        parser.error("--requests must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    rate = args.arrival_rate
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        parser.error("--arrival-rate must be positive and finite")

    root = Path(__file__).resolve().parents[1]
    source = root / "results" / "static-batch" / "workloads.json"
    if not source.is_file():
        parser.error("Run python -m benchmarks.bench_batch first to save the workloads")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    requests = requests_from_manifest(manifest).get(args.workload, [])[:args.requests]
    if not requests:
        parser.error(f"The saved manifest has no requests for {args.workload}")
    interval_ms = manifest.get("arrival_interval_ms")
    nominal_rate = 1000 / interval_ms if interval_ms and args.workload.startswith("mixed-realtime") else None
    if rate is not None:
        if nominal_rate is None:
            parser.error("--arrival-rate requires a timed workload with a saved arrival interval")
        requests = [replace(row, arrival_ms=row.arrival_ms * nominal_rate / rate) for row in requests]
        nominal_rate = rate

    try:
        timings, elapsed = asyncio.run(replay(requests, args.url, args.cafile, args.timeout))
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    targets = tuple(manifest.get("latency_targets_ms", (500.0, 50.0)))
    report = {
        "url": args.url, "workload": args.workload, "workload_source": str(source.relative_to(root)),
        "nominal_arrival_rate": nominal_rate, "timeout_seconds": args.timeout,
        **summarize(timings, elapsed, targets),
    }
    location = "local" if url.hostname in {"localhost", "127.0.0.1", "::1"} else "remote"
    case = args.workload if rate is None else f"{args.workload}-{rate:g}rps"
    destination = root / "results" / "https-load" / location / case
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (destination / "workload.json").write_text(
        json.dumps([asdict(row) for row in requests], indent=2) + "\n", encoding="utf-8",
    )
    with (destination / "request_timings.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(RequestTiming)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in timings)
    print(
        f"{report['completed']}/{report['requests']} completed, "
        f"{report['output_tokens_per_second']:.0f} output tokens/s, "
        f"{report['goodput_requests_per_second']:.2f} good requests/s\nSaved {destination}"
    )


if __name__ == "__main__":
    main()
