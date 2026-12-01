# coding=utf-8
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch


# CUDA graph capture is process-global enough that unrelated model kernels in
# another thread can invalidate it. Share this lock between ASR graph capture and
# auxiliary GPU generation paths that may run concurrently in the service.
CUDA_GRAPH_CAPTURE_LOCK = threading.Lock()


@contextmanager
def cuda_graph_warmup_stream(device: torch.device) -> Iterator[None]:
    current = torch.cuda.current_stream(device)
    if current != torch.cuda.default_stream(device):
        # Reuse the cuBLAS workspace already owned by this stream.
        yield
        return

    side = torch.cuda.Stream(device=device)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        yield
    current.wait_stream(side)


__all__ = ["CUDA_GRAPH_CAPTURE_LOCK", "cuda_graph_warmup_stream"]
