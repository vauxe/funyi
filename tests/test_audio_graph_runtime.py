from __future__ import annotations

import torch

from qwen3_asr_runtime.audio_graph_runtime import AudioEncoderCoreCudaGraph


class _FakeTower:
    def __init__(self) -> None:
        self.core_calls = 0

    def _forward_encoder_core(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        self.core_calls += 1
        return hidden_states * 2 + cu_seqlens[-1].to(hidden_states.dtype)


class _FakeGraph:
    def __init__(self, runtime: "_TestableAudioGraph") -> None:
        self.runtime = runtime
        self.replay_count = 0
        self.reset_count = 0

    def replay(self) -> None:
        self.replay_count += 1
        output = self.runtime._original_forward(
            self.runtime._static_hidden_states,
            self.runtime._static_cu_seqlens,
        )
        self.runtime._output.copy_(output)

    def reset(self) -> None:
        self.reset_count += 1


class _TestableAudioGraph(AudioEncoderCoreCudaGraph):
    def _capture_allowed(self, hidden_states: torch.Tensor) -> bool:
        del hidden_states
        return True

    def _capture_graph(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> None:
        self._static_hidden_states = hidden_states.clone()
        self._static_cu_seqlens = cu_seqlens.clone()
        self._output = self._original_forward(
            self._static_hidden_states,
            self._static_cu_seqlens,
        ).clone()
        self._graph = _FakeGraph(self)
        self._signature = self._input_signature(hidden_states, cu_seqlens)


def test_audio_graph_replays_same_shape_and_returns_owned_output() -> None:
    tower = _FakeTower()
    runtime = _TestableAudioGraph(tower)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)

    first = runtime(torch.tensor([[1.0], [2.0]]), cu_seqlens)
    second = runtime(torch.tensor([[3.0], [4.0]]), cu_seqlens)

    assert torch.equal(first, torch.tensor([[4.0], [6.0]]))
    assert torch.equal(second, torch.tensor([[8.0], [10.0]]))
    assert runtime._graph.replay_count == 1
    assert second.data_ptr() != runtime._output.data_ptr()


def test_audio_graph_falls_back_for_a_different_shape() -> None:
    tower = _FakeTower()
    runtime = _TestableAudioGraph(tower)
    runtime(torch.ones((2, 1)), torch.tensor([0, 2], dtype=torch.int32))
    graph = runtime._graph

    output = runtime(torch.ones((3, 1)), torch.tensor([0, 3], dtype=torch.int32))

    assert torch.equal(output, torch.full((3, 1), 5.0))
    assert graph.replay_count == 0


def test_frozen_audio_graph_survives_streaming_state_resets() -> None:
    tower = _FakeTower()
    runtime = _TestableAudioGraph(tower)
    hidden_states = torch.ones((2, 1))
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    runtime(hidden_states, cu_seqlens)
    graph = runtime._graph

    runtime.freeze_runtime_capture()
    runtime.reset_runtime()
    output = runtime(hidden_states, cu_seqlens)

    assert runtime.runtime_capture_enabled is False
    assert runtime._graph is graph
    assert graph.reset_count == 0
    assert torch.equal(output, torch.full((2, 1), 4.0))
