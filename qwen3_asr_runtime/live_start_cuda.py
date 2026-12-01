from __future__ import annotations

from functools import partial
from typing import Any, Callable

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast

from .audio_graph_runtime import AudioEncoderCoreCudaGraph
from .cuda_serialization import CUDA_GRAPH_CAPTURE_LOCK
from .decode_runtime import CudaGraphDecoder, _StaticPrefillCache


class TextPrefillCudaGraphs:
    @classmethod
    def install(
        cls,
        decoder: CudaGraphDecoder,
        audio: AudioEncoderCoreCudaGraph,
        sizes: tuple[int, ...],
    ) -> TextPrefillCudaGraphs | None:
        assert audio._graph is not None
        assert audio._static_hidden_states is not None
        assert audio._output is not None
        assert decoder._buffers is not None
        assert decoder._static_cache is not None
        width = decoder.text_config.hidden_size
        capacity = min(
            audio._static_hidden_states.numel() // width,
            audio._output.numel() // width,
            decoder._buffers.attention_mask.numel() // 3,
        )
        supported = tuple(size for size in sizes if size <= capacity)
        if not supported:
            return None
        text = decoder.thinker.model
        graphs = cls(text.forward, decoder, audio, supported)
        text.forward = graphs
        return graphs

    @torch.inference_mode()
    def __init__(
        self,
        forward: Callable[..., BaseModelOutputWithPast],
        decoder: CudaGraphDecoder,
        audio: AudioEncoderCoreCudaGraph,
        sizes: tuple[int, ...],
    ) -> None:
        self.forward = forward
        self.cache = decoder._static_cache
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        largest = max(sizes)
        width = decoder.text_config.hidden_size
        elements = largest * width
        self.inputs = audio._static_hidden_states.view(-1)[:elements].view(
            1, largest, width
        )
        self.outputs = audio._output.view(-1)[:elements].view_as(self.inputs)
        # Prefill and decode stage their positions and masks at different times.
        self.positions = decoder._buffers.attention_mask[0, : 3 * largest].view(
            3, 1, largest
        )
        self.cache_positions = torch.arange(largest, device=decoder.device)
        self.positions.copy_(self.cache_positions.view(1, 1, -1))
        self.mask = torch.ones((1, largest), dtype=torch.long, device=decoder.device)
        past = _StaticPrefillCache(self.cache, decoder._copy_kv_layer)
        pool = audio._graph.pool()
        with CUDA_GRAPH_CAPTURE_LOCK:
            for size in sizes:
                prefill = partial(
                    forward,
                    inputs_embeds=self.inputs[:, :size],
                    position_ids=self.positions[:, :, :size],
                    attention_mask=self.mask[:, :size],
                    cache_position=self.cache_positions[:size],
                    past_key_values=past,
                    use_cache=True,
                )
                output = self.outputs[:, :size]
                output.copy_(prefill().last_hidden_state)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    output.copy_(prefill().last_hidden_state)
                self.graphs[size] = graph

    def __call__(self, *args: Any, **kwargs: Any) -> BaseModelOutputWithPast:
        past = kwargs.get("past_key_values")
        if isinstance(past, _StaticPrefillCache) and past.cache is self.cache:
            inputs = kwargs["inputs_embeds"]
            size = inputs.size(1)
            graph = self.graphs.get(size)
            if graph is not None:
                self.inputs[:, :size].copy_(inputs)
                self.positions[:, :, :size].copy_(kwargs["position_ids"])
                graph.replay()
                return BaseModelOutputWithPast(
                    last_hidden_state=self.outputs[:, :size].clone(),
                    past_key_values=past,
                )
        return self.forward(*args, **kwargs)
