from types import SimpleNamespace
from unittest.mock import patch

import pytest

import tools.sweep_streaming_cer_vs_srt as sweep


class _RecordingModel:
    def __init__(self, *, prewarm_result: bool = True) -> None:
        self.prewarm_result = prewarm_result
        self.eval_count = 0
        self.prewarm_calls: list[dict[str, object]] = []

    def eval(self) -> "_RecordingModel":
        self.eval_count += 1
        return self

    def prewarm_realtime_cuda_graph(self, **kwargs: object) -> bool:
        self.prewarm_calls.append(dict(kwargs))
        return self.prewarm_result


def _args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "model": "dummy-model",
        "dtype": "bfloat16",
        "device_map": "cuda:0",
        "attn_implementation": "sdpa",
        "max_new_tokens": 512,
        "flashinfer": True,
        "fused_rmsnorm": True,
        "fused_linears": True,
        "quantized_linears": False,
        "cuda_graph_len_bucket": 64,
        "audio_cuda_graph": False,
        "prewarm_cuda_graph": True,
        "max_window_sec": 20.0,
        "max_prefix_tokens": 64,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_graph_candidate_enables_audio_graph_and_prewarms_fixed_live_shape() -> None:
    model = _RecordingModel()
    args = _args(audio_cuda_graph=True)

    with patch.object(
        sweep.Qwen3ASRModel, "from_pretrained", return_value=model
    ) as load_model:
        loaded = sweep._load_model(args, "graph", force_language=None)

    assert loaded is model
    assert model.eval_count == 1
    assert load_model.call_args.kwargs["audio_cuda_graph"] is True
    assert model.prewarm_calls == [
        {
            "language": None,
            "max_window_sec": 20.0,
            "max_prefix_tokens": 64,
        }
    ]


def test_graph_baseline_prewarms_without_enabling_audio_graph() -> None:
    model = _RecordingModel()
    args = _args(audio_cuda_graph=False)

    with patch.object(
        sweep.Qwen3ASRModel, "from_pretrained", return_value=model
    ) as load_model:
        sweep._load_model(args, "graph", force_language="Chinese")

    assert "audio_cuda_graph" not in load_model.call_args.kwargs
    assert model.prewarm_calls == [
        {
            "language": "Chinese",
            "max_window_sec": 20.0,
            "max_prefix_tokens": 64,
        }
    ]


@pytest.mark.parametrize(
    ("args", "paths", "message"),
    [
        (
            _args(audio_cuda_graph=True, prewarm_cuda_graph=False),
            ["graph"],
            "requires --prewarm-cuda-graph",
        ),
        (_args(), ["base"], "requires the graph path"),
        (_args(max_window_sec=None), ["graph"], "requires --max-window-sec"),
        (_args(max_prefix_tokens=None), ["graph"], "requires --max-prefix-tokens"),
    ],
)
def test_cuda_graph_sweep_options_reject_non_comparable_profiles(
    args: SimpleNamespace, paths: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        sweep._validate_cuda_graph_sweep_args(args, paths)


def test_graph_prewarm_failure_stops_the_sweep() -> None:
    model = _RecordingModel(prewarm_result=False)

    with patch.object(sweep.Qwen3ASRModel, "from_pretrained", return_value=model):
        with pytest.raises(RuntimeError, match="CUDA graph prewarm failed"):
            sweep._load_model(_args(), "graph", force_language=None)


def test_legacy_resume_config_treats_missing_graph_flags_as_disabled() -> None:
    config = sweep._resume_config({})

    assert config["prewarm_cuda_graph"] is False
    assert config["audio_cuda_graph"] is False
