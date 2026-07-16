from contextlib import contextmanager
from functools import cache
from os import getenv
from typing import Iterator

import torch
from torch.profiler import record_function


@cache
def nvtx_enabled() -> bool:
    """Return whether CUDA NVTX ranges should be emitted."""
    return (
        getenv("MILLIVID_NVTX", "1") != "0"
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "nvtx")
    )


@contextmanager
def nvtx_range(message: str) -> Iterator[None]:
    if not nvtx_enabled():
        yield
        return

    torch.cuda.nvtx.range_push(message)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@contextmanager
def record_nvtx(message: str) -> Iterator[None]:
    with record_function(message), nvtx_range(message):
        yield


def nvtx_mark(message: str) -> None:
    if nvtx_enabled():
        torch.cuda.nvtx.mark(message)
