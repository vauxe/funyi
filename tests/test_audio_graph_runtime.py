from __future__ import annotations

import pytest
import torch

from qwen3_asr_runtime.audio_graph_runtime import AudioEncoderCoreCudaGraph


class _FakeTower:
    def __init__(self) -> None:
        self.core_calls = 0

    def _forward_encoder_core(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        window_size: int | None = None,
    ) -> torch.Tensor:
        self.core_calls += 1
        return (
            hidden_states * 2
            + cu_seqlens[-1].to(hidden_states.dtype)
            + (window_size or 0)
        )


class _FakeGraph:
    def __init__(self, runtime: "_TestableAudioGraph", window_size: int | None) -> None:
        self.runtime = runtime
        self.window_size = window_size
        self.replay_count = 0
        self.reset_count = 0

    def replay(self) -> None:
        self.replay_count += 1
        output = self.runtime._original_forward(
            self.runtime._static_hidden_states,
            self.runtime._static_cu_seqlens,
            self.window_size,
        )
        self.runtime._output.copy_(output)

    def reset(self) -> None:
        self.reset_count += 1


class _TestableAudioGraph(AudioEncoderCoreCudaGraph):
    def _capture_allowed(self, hidden_states: torch.Tensor) -> bool:
        del hidden_states
        return True

    def _capture_graph(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        window_size: int | None,
    ) -> None:
        self._static_hidden_states = hidden_states.clone()
        self._static_cu_seqlens = cu_seqlens.clone()
        self._output = self._original_forward(
            self._static_hidden_states,
            self._static_cu_seqlens,
            window_size,
        ).clone()
        self._graph = _FakeGraph(self, window_size)
        self._signature = self._input_signature(hidden_states, cu_seqlens, window_size)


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


def test_audio_graph_falls_back_for_a_different_window_size() -> None:
    runtime = _TestableAudioGraph(_FakeTower())
    hidden_states = torch.ones((9, 1))
    boundaries = torch.tensor([0, 3, 6, 9], dtype=torch.int32)
    runtime(hidden_states, boundaries, 3)

    other_boundaries = torch.tensor([0, 4, 8, 9], dtype=torch.int32)
    output = runtime(hidden_states, other_boundaries, 4)

    assert torch.equal(output, torch.full((9, 1), 15.0))
    assert runtime._graph.replay_count == 0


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prewarmed_audio_shapes_share_buffers_without_overwriting_results() -> None:
    tower = _FakeTower()
    runtime = AudioEncoderCoreCudaGraph(tower)
    full = torch.arange(8, device="cuda", dtype=torch.float32).view(-1, 1)
    bounds = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    first = runtime(full, bounds)
    torch.testing.assert_close(first, 2 * full + 8)
    runtime.prewarm_single_window_shapes((3, 5))
    runtime.freeze_runtime_capture()
    captured_calls = tower.core_calls

    three = runtime(full[:3] + 1, bounds)
    eight = runtime(full + 2, bounds)
    five = runtime(full[:5] + 3, bounds)

    torch.testing.assert_close(three, 2 * (full[:3] + 1) + 8)
    torch.testing.assert_close(eight, 2 * (full + 2) + 8)
    torch.testing.assert_close(five, 2 * (full[:5] + 3) + 8)
    assert tower.core_calls == captured_calls
