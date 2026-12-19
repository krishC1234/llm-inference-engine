"""Run the local inference app with a foreground Tailscale Funnel."""
from __future__ import annotations

import asyncio
import signal
from contextlib import suppress

import uvicorn
from fastapi import FastAPI


async def serve_public(app: FastAPI, port: int, tailscale: str) -> None:
    """Publish the loopback server while both processes are running."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, workers=1))

    async def publish() -> None:
        while not server.started:
            await asyncio.sleep(0.1)
        funnel = await asyncio.create_subprocess_exec(tailscale, "funnel", f"http://127.0.0.1:{port}")
        try:
            status = await funnel.wait()
            if status:
                raise RuntimeError(f"Tailscale Funnel exited with status {status}")
        finally:
            if funnel.returncode is None:
                with suppress(ProcessLookupError):
                    funnel.send_signal(signal.SIGINT)
                try:
                    await asyncio.wait_for(funnel.wait(), timeout=5)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        funnel.kill()
                    await funnel.wait()

    api_task = asyncio.create_task(server.serve())
    funnel_task = asyncio.create_task(publish())
    try:
        finished, _ = await asyncio.wait((api_task, funnel_task), return_when=asyncio.FIRST_COMPLETED)
        for task in finished:
            task.result()
        if not server.started:
            raise RuntimeError("The local inference server did not start")
    finally:
        server.should_exit = True
        funnel_task.cancel()
        await asyncio.gather(api_task, funnel_task, return_exceptions=True)
