"""Load and launch FP16 CUDA paged attention."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=None)
def load_paged_attention(device: torch.device, head_dim: int):
    """Compile and cache a launcher for the selected GPU and head dimension."""
    from cuda.bindings import driver, nvrtc

    def check(result):
        status, *values = result
        if status.value != 0:
            raise RuntimeError(f"CUDA paged attention failed: {status.name}")
        return values[0] if values else None

    source = Path(__file__).with_name("fused_paged_attention.cu")
    major, minor = torch.cuda.get_device_capability(device)
    options = [f"--gpu-architecture=sm_{major}{minor}".encode(), f"-DHEAD_DIM={head_dim}".encode()]
    program = check(nvrtc.nvrtcCreateProgram(source.read_bytes(), source.name.encode(), 0, [], []))
    try:
        status, = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status.value != 0:
            log = bytearray(check(nvrtc.nvrtcGetProgramLogSize(program)))
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\0"))
        binary = bytearray(check(nvrtc.nvrtcGetCUBINSize(program)))
        check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        check(nvrtc.nvrtcDestroyProgram(program))

    with torch.cuda.device(device):
        # NVRTC can compile before PyTorch has created a context on this GPU.
        torch.cuda.synchronize(device)
        module = check(driver.cuModuleLoadData(binary))
        kernel = check(driver.cuModuleGetFunction(module, b"fused_paged_attention"))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    types = (pointer, pointer, pointer, pointer, pointer, integer, integer, integer, ctypes.c_float, pointer)

    def launch(queries, keys, values, pages, output, block_size, scale, metadata):
        query_count, heads, _, _ = queries.shape
        _, kv_heads, _ = keys.shape
        stream = torch.cuda.current_stream(device).cuda_stream
        args = tuple(tensor.data_ptr() for tensor in (queries, keys, values, pages, output))
        args += (pages.shape[1], block_size, kv_heads, scale, metadata.data_ptr())
        check(driver.cuLaunchKernel(kernel, heads, query_count, 1, 128, 1, 1, 0, stream, (args, types), 0))

    return launch


def launch_fused_paged_attention(
    queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
    pages: torch.Tensor, block_size: int, scale: float, *, metadata: torch.Tensor,
) -> torch.Tensor:
    """Attend directly over physical KV pages for each query."""
    with torch.cuda.device(queries.device):
        launch = load_paged_attention(queries.device, queries.shape[-1])
        queries = queries.contiguous()
        output = torch.empty_like(queries)
        launch(queries, keys, values, pages, output, block_size, scale, metadata)
    return output
