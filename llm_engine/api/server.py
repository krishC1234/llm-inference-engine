"""Serve the paged continuous-batching engine over HTTPS."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from time import perf_counter

import uvicorn
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send
from tokenizers.decoders import DecodeStream

from ..config import DEFAULT_MODEL
from ..core.engine import ContinuousBatchEngine
from ..core.request import Request
from ..model.runner import ModelRunner
from ..sampling.sampler import SamplingParams
from .funnel import serve_public
from .protocol import GenerateRequest, GenerateResponse


DEFAULT_BATCH_SIZE = 32
DEFAULT_KV_BLOCKS = 2048
STATIC_DIR = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)

StreamEvent = dict[str, str | float] | GenerateResponse | HTTPException


@dataclass
class GenerationJob:
    request_id: int
    body: GenerateRequest
    events: asyncio.Queue[StreamEvent] = field(default_factory=asyncio.Queue)
    closed: bool = False
    decoder: DecodeStream | None = None
    output_ids: list[int] = field(default_factory=list)
    submitted_at: float = field(default_factory=perf_counter)
    first_token_at: float | None = None
    last_token_at: float | None = None

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_at is None:
            return None
        return (self.first_token_at - self.submitted_at) * 1000

    def decode_token(self, tokenizer, token: int) -> dict[str, str | float] | None:
        """Decode a text delta, or a full snapshot for a slow tokenizer."""
        self.output_ids.append(token)
        if self.decoder is not None:
            try:
                piece = self.decoder.step(tokenizer.backend_tokenizer, token)
            except Exception:
                logger.debug("Falling back to full decoding for request %s", self.request_id, exc_info=True)
                self.decoder = None
            else:
                return {"delta": piece} if piece else None
        return {"text": tokenizer.decode(self.output_ids)}


def _advance(
    engine: ContinuousBatchEngine, arrivals: list[GenerationJob], pending: dict[int, GenerationJob],
    cancelled: set[int],
) -> list[tuple[int, StreamEvent]]:
    """Submit newly arrived prompts and run one engine step on its owning thread."""
    if cancelled:
        engine.cancel(cancelled)
    tokenizer = engine.runner.tokenizer
    replies: list[tuple[int, StreamEvent]] = []
    for job in arrivals:
        try:
            prompt = job.body.prompt
            if not prompt.strip():
                raise ValueError("Prompt must contain text")
            if getattr(tokenizer, "chat_template", None):
                prompt_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=False,
                )
            else:
                prompt_ids = tokenizer.encode(prompt)
            if getattr(tokenizer, "backend_tokenizer", None) is not None:
                job.decoder = DecodeStream()
            engine.submit(Request(
                request_id=job.request_id,
                prompt_ids=tuple(prompt_ids),
                params=SamplingParams(
                    temperature=0.7 if job.body.do_sample else 0.0,
                    top_p=0.9 if job.body.do_sample else None,
                    repetition_penalty=1.1 if job.body.do_sample else 1.0,
                    max_tokens=job.body.max_tokens or engine.cache.capacity,
                    stop_token_id=tokenizer.eos_token_id,
                ),
            ))
        except ValueError as error:
            job.decoder = None
            replies.append((job.request_id, HTTPException(status_code=422, detail=str(error))))

    if engine.has_work:
        step = engine.step()
        token_time = perf_counter()
        for request_id, token in step.tokens.items():
            job = pending[request_id]
            is_first_token = job.first_token_at is None
            if is_first_token:
                job.first_token_at = token_time
            job.last_token_at = token_time
            if not job.closed and request_id not in step.completed:
                event = job.decode_token(tokenizer, token) or {}
                if is_first_token:
                    event["ttft_ms"] = (token_time - job.submitted_at) * 1000
                if event:
                    replies.append((request_id, event))
        for request_id, ids in step.completed.items():
            job = pending[request_id]
            job.decoder = None
            text = tokenizer.decode(ids)
            tpot_ms = None
            if len(ids) > 1 and job.first_token_at is not None and job.last_token_at is not None:
                tpot_ms = (job.last_token_at - job.first_token_at) * 1000 / (len(ids) - 1)
            replies.append((request_id, GenerateResponse(
                text=text, output_tokens=len(ids), ttft_ms=job.ttft_ms, tpot_ms=tpot_ms,
                total_ms=(perf_counter() - job.submitted_at) * 1000,
            )))
    return replies


async def _serve(
    engine: ContinuousBatchEngine,
    jobs: asyncio.Queue[GenerationJob],
    executor: ThreadPoolExecutor,
) -> None:
    """Feed new jobs between model steps and publish their stream events."""
    loop = asyncio.get_running_loop()
    pending: dict[int, GenerationJob] = {}
    try:
        while True:
            arrivals = [] if pending else [await jobs.get()]
            arrivals.extend(jobs.get_nowait() for _ in range(jobs.qsize()))
            arrivals = [job for job in arrivals if not job.closed]
            pending.update((job.request_id, job) for job in arrivals)

            cancelled = {request_id for request_id, job in pending.items() if job.closed}
            replies = await loop.run_in_executor(executor, _advance, engine, arrivals, pending, cancelled)
            for request_id in cancelled:
                del pending[request_id]
            for request_id, event in replies:
                job = pending[request_id]
                if not job.closed:
                    job.events.put_nowait(event)
                if isinstance(event, (GenerateResponse, HTTPException)):
                    del pending[request_id]
    except Exception:
        logger.exception("The generation worker stopped")
    finally:
        while not jobs.empty():
            job = jobs.get_nowait()
            pending[job.request_id] = job
        for job in pending.values():
            if not job.closed:
                job.events.put_nowait(HTTPException(status_code=503, detail="Generation worker is unavailable"))


async def _wait_for_disconnect(request: HTTPRequest) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _first_event(request: HTTPRequest, job: GenerationJob) -> StreamEvent | None:
    """Wait for the worker's first event or for the client to disconnect."""
    first = asyncio.create_task(job.events.get())
    disconnected = asyncio.create_task(_wait_for_disconnect(request))
    try:
        await asyncio.wait((first, disconnected), return_when=asyncio.FIRST_COMPLETED)
        return None if disconnected.done() else first.result()
    finally:
        first.cancel()
        disconnected.cancel()
        await asyncio.gather(first, disconnected, return_exceptions=True)


async def _stream_events(job: GenerationJob, event: StreamEvent) -> AsyncIterator[str]:
    """Format generation updates as server-sent events."""
    while isinstance(event, dict):
        yield f"data: {json.dumps(event)}\n\n"
        event = await job.events.get()

    if isinstance(event, HTTPException):
        payload = {"error": event.detail}
    else:
        payload = {
            "text": event.text,
            "output_tokens": event.output_tokens,
            "ttft_ms": event.ttft_ms,
            "tpot_ms": event.tpot_ms,
            "total_ms": event.total_ms,
            "done": True,
        }
    yield f"data: {json.dumps(payload)}\n\n"


class GenerationStream(StreamingResponse):
    """Mark the job closed even if the HTTP send is interrupted between events."""

    def __init__(self, job: GenerationJob, first: StreamEvent):
        super().__init__(
            _stream_events(job, first),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self.job = job

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.job.closed = True


def create_app(
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    kv_blocks: int = DEFAULT_KV_BLOCKS,
    *,
    cuda_paged_attention: bool = True,
    prefix_caching: bool = True,
) -> FastAPI:
    """Create the web UI and API around a single long-lived model and cache."""
    request_ids = count()

    def load_engine() -> ContinuousBatchEngine:
        runner = ModelRunner.load(model_name, cuda_paged_attention=cuda_paged_attention)
        if runner.model.config.model_type != "llama":
            raise ValueError("The serving engine requires a Llama model")
        return ContinuousBatchEngine(
            runner, batch_size, runner.config.max_position, kv_blocks=kv_blocks, prefix_caching=prefix_caching,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference") as executor:
            engine = await loop.run_in_executor(executor, load_engine)
            app.state.jobs = asyncio.Queue()
            app.state.worker = asyncio.create_task(_serve(engine, app.state.jobs, executor))
            try:
                yield
            finally:
                app.state.worker.cancel()
                with suppress(asyncio.CancelledError):
                    await app.state.worker

    app = FastAPI(
        title="Krish’s LLM Engine", lifespan=lifespan,
        docs_url=None, redoc_url=None,
    )
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.post(
        "/generate",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def generate(body: GenerateRequest, request: HTTPRequest) -> Response:
        if app.state.worker.done():
            raise HTTPException(status_code=503, detail="Generation worker is unavailable")
        job = GenerationJob(next(request_ids), body)
        app.state.jobs.put_nowait(job)
        try:
            first = await _first_event(request, job)
        except asyncio.CancelledError:
            job.closed = True
            raise
        if first is None:
            job.closed = True
            return Response(status_code=204)
        if isinstance(first, HTTPException):
            raise first
        return GenerationStream(job, first)

    return app


def main() -> None:
    """Launch local HTTPS or publish the app through a Tailscale Funnel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certfile", help="Certificate for local HTTPS.")
    parser.add_argument("--keyfile", help="Private key for local HTTPS.")
    parser.add_argument("--public", action="store_true", help="Publish through Tailscale Funnel for this run.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--kv-blocks", type=int, default=DEFAULT_KV_BLOCKS)
    parser.add_argument(
        "--prefix-caching", action=argparse.BooleanOptionalAction, default=True,
        help="Reuse exact prompt prefixes from the KV pool (default).",
    )
    parser.add_argument(
        "--cuda-paged-attention", action=argparse.BooleanOptionalAction, default=True,
        help="Use fused CUDA attention on eligible prefill, decode, and mixed steps (default).",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.kv_blocks < 1:
        parser.error("--batch-size and --kv-blocks must be positive")

    app_options = {
        "cuda_paged_attention": args.cuda_paged_attention,
        "prefix_caching": args.prefix_caching,
    }
    if args.public:
        if args.host != "127.0.0.1" or args.certfile or args.keyfile:
            parser.error("--public uses a loopback origin and Tailscale-managed HTTPS. Omit --host, --certfile, and --keyfile.")
        if not 1 <= args.port <= 65535:
            parser.error("--public requires a fixed local port from 1 to 65535")
        tailscale = shutil.which("tailscale")
        if tailscale is None:
            parser.error("--public requires the tailscale CLI on PATH")
        app = create_app(args.model, args.batch_size, args.kv_blocks, **app_options)
        try:
            asyncio.run(serve_public(app, args.port, tailscale))
        except KeyboardInterrupt:
            pass
        except (OSError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
        return

    if not args.certfile or not args.keyfile:
        parser.error("Local HTTPS requires --certfile and --keyfile")
    uvicorn.run(
        create_app(args.model, args.batch_size, args.kv_blocks, **app_options),
        host=args.host, port=args.port, workers=1,
        ssl_certfile=args.certfile, ssl_keyfile=args.keyfile,
    )


if __name__ == "__main__":
    main()
