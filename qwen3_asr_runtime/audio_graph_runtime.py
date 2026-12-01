# coding=utf-8
from __future__ import annotations

from typing import Any, Callable, Protocol

import torch

from .cuda_serialization import CUDA_GRAPH_CAPTURE_LOCK, cuda_graph_warmup_stream


class _CudaGraphLike(Protocol):
    def replay(self) -> None: ...

    def reset(self) -> None: ...

    def pool(self) -> tuple[int, int]: ...


class AudioEncoderCoreCudaGraph:
    """Capture the fixed-shape transformer core of the ASR audio encoder.

    Audio packing and convolution stay eager because their shapes can vary.
    Identical inputs replay the encoder layers and final projections at their
    captured shape. The realtime service can prewarm shorter single-window
    shapes into the same memory pool. Other shapes use the eager core.
    """

    def __init__(self, audio_tower: Any) -> None:
        original_forward = getattr(audio_tower, "_forward_encoder_core", None)
        if original_forward is None:
            raise RuntimeError(
                "audio_cuda_graph requires an audio tower with _forward_encoder_core"
            )
        self._original_forward: Callable[
            [torch.Tensor, torch.Tensor, int | None], torch.Tensor
        ]
        self._original_forward = original_forward
        self._graph: _CudaGraphLike | None = None
        self._static_hidden_states: torch.Tensor | None = None
        self._static_cu_seqlens: torch.Tensor | None = None
        self._output: torch.Tensor | None = None
        self._signature: tuple[Any, ...] | None = None
        self._short_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._runtime_capture_enabled = True

    @property
    def runtime_capture_enabled(self) -> bool:
        return self._runtime_capture_enabled

    @staticmethod
    def _input_signature(
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        window_size: int | None = None,
    ) -> tuple[Any, ...]:
        return (
            tuple(hidden_states.shape),
            hidden_states.dtype,
            hidden_states.device,
            tuple(cu_seqlens.shape),
            cu_seqlens.dtype,
            cu_seqlens.device,
            window_size,
        )

    def _capture_allowed(self, hidden_states: torch.Tensor) -> bool:
        if hidden_states.device.type != "cuda" or not torch.cuda.is_available():
            return False
        try:
            return not torch.cuda.is_current_stream_capturing()
        except Exception:
            return False

    @torch.inference_mode()
    def __call__(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        window_size: int | None = None,
    ) -> torch.Tensor:
        signature = self._input_signature(hidden_states, cu_seqlens, window_size)
        graph = (
            self._graph
            if signature == self._signature
            else self._short_graphs.get(signature)
        )
        if graph is not None:
            assert self._static_hidden_states is not None
            assert self._static_cu_seqlens is not None
            assert self._output is not None
            count = hidden_states.size(0)
            self._static_hidden_states[:count].copy_(hidden_states)
            self._static_cu_seqlens[: cu_seqlens.numel()].copy_(cu_seqlens)
            graph.replay()
            # get_audio_features can retain multiple audio outputs until torch.cat;
            # return owned storage so a later replay cannot overwrite an earlier item.
            return self._output[:count].clone()

        if (
            self._graph is None
            and self._runtime_capture_enabled
            and self._capture_allowed(hidden_states)
        ):
            self._capture_graph(hidden_states, cu_seqlens, window_size)
            assert self._output is not None
            return self._output.clone()

        return self._original_forward(hidden_states, cu_seqlens, window_size)

    def _capture_graph(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        window_size: int | None,
    ) -> None:
        static_hidden_states = torch.empty_like(hidden_states)
        static_cu_seqlens = torch.empty_like(cu_seqlens)
        static_hidden_states.copy_(hidden_states)
        static_cu_seqlens.copy_(cu_seqlens)

        with CUDA_GRAPH_CAPTURE_LOCK:
            with cuda_graph_warmup_stream(hidden_states.device):
                for _ in range(3):
                    self._original_forward(
                        static_hidden_states,
                        static_cu_seqlens,
                        window_size,
                    )

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self._original_forward(
                    static_hidden_states,
                    static_cu_seqlens,
                    window_size,
                )

        graph.replay()
        self._static_hidden_states = static_hidden_states
        self._static_cu_seqlens = static_cu_seqlens
        self._output = output
        self._signature = self._input_signature(hidden_states, cu_seqlens, window_size)
        self._graph = graph

    @torch.inference_mode()
    def prewarm_single_window_shapes(self, lengths: tuple[int, ...]) -> None:
        assert self._graph is not None
        assert self._static_hidden_states is not None
        assert self._static_cu_seqlens is not None
        assert self._output is not None
        pool = self._graph.pool()
        boundaries = self._static_cu_seqlens[:2]
        with CUDA_GRAPH_CAPTURE_LOCK:
            for length in lengths:
                if length >= self._static_hidden_states.size(0):
                    continue
                inputs = self._static_hidden_states[:length]
                output = self._output[:length]
                boundaries[0] = 0
                boundaries[1] = length
                self._original_forward(inputs, boundaries, None)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    output.copy_(self._original_forward(inputs, boundaries, None))
                self._short_graphs[self._input_signature(inputs, boundaries)] = graph

    def freeze_runtime_capture(self) -> None:
        if self._graph is None:
            raise RuntimeError(
                "cannot freeze audio CUDA graph capture before a graph is captured"
            )
        self._runtime_capture_enabled = False

    def reset_runtime(self) -> None:
        if not self._runtime_capture_enabled and self._graph is not None:
            return
        graph = self._graph
        if graph is not None:
            graph.reset()
        self._short_graphs.clear()
        self._graph = None
        self._static_hidden_states = None
        self._static_cu_seqlens = None
        self._output = None
        self._signature = None


__all__ = ["AudioEncoderCoreCudaGraph"]
