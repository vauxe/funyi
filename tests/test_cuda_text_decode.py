from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120 CUDA",
)


def test_decode_swiglu_matches_torch_bfloat16_rounding() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import _decode_swiglu

    gate = torch.arange(1 << 16, device="cuda").to(torch.int16).view(torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(32)
    up = torch.randn(
        gate.shape, dtype=gate.dtype, device=gate.device, generator=generator
    )
    gate_up = torch.cat((gate, up))
    _decode_swiglu[(gate.numel() // 256,)](
        gate_up,
        gate.numel(),
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    result = gate_up[: gate.numel()]
    expected = F.silu(gate) * up
    assert torch.equal(result.isnan(), expected.isnan())
    numeric = ~expected.isnan()
    assert torch.equal(
        result.view(torch.int16)[numeric], expected.view(torch.int16)[numeric]
    )


def test_decode_rotary_matches_equal_positions_on_all_axes() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import _decode_rotary
    from qwen3_asr_runtime.hf_qwen3_asr.configuration_qwen3_asr import (
        Qwen3ASRTextConfig,
    )
    from qwen3_asr_runtime.hf_qwen3_asr.modeling_qwen3_asr import (
        Qwen3ASRThinkerTextRotaryEmbedding,
    )

    rotary = Qwen3ASRThinkerTextRotaryEmbedding(
        Qwen3ASRTextConfig(
            head_dim=128, rope_theta=1_000_000, rope_scaling={"rope_type": "default"}
        ),
        device="cuda",
    )
    hidden = torch.empty((1, 1, 2048), dtype=torch.bfloat16, device="cuda")
    cos = hidden.new_empty(128)
    sin = torch.empty_like(cos)
    for position in (-1, 0, 1, 112, 895, 32767):
        ids = torch.full((3, 1, 1), position, dtype=torch.long, device="cuda")
        expected_cos, expected_sin = rotary(hidden, ids)
        _decode_rotary[(1,)](
            rotary.inv_freq,
            ids,
            cos,
            sin,
            rotary.attention_scaling,
            rotary.inv_freq.numel(),
            num_warps=1,
        )
        assert torch.equal(
            cos.view(torch.int16), expected_cos.flatten().view(torch.int16)
        )
        assert torch.equal(
            sin.view(torch.int16), expected_sin.flatten().view(torch.int16)
        )


def test_residual_rms_matches_torch_bfloat16() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import residual_rms_norm

    generator = torch.Generator(device="cuda").manual_seed(32)
    x = torch.randn(
        1, 1, 2048, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    residual = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    weight = torch.randn(2048, dtype=x.dtype, device=x.device, generator=generator)
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)

    output, combined = residual_rms_norm(x, residual, norm)

    torch.testing.assert_close(combined, x + residual, rtol=0, atol=0)
    expected = F.rms_norm(x + residual, (2048,), weight, norm.variance_epsilon)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_qkv_preparation_matches_torch_and_writes_one_cache_position() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import _prepare_qkv
    from qwen3_asr_runtime.hf_qwen3_asr.modeling_qwen3_asr import apply_rotary_pos_emb

    generator = torch.Generator(device="cuda").manual_seed(38)
    options = {
        "device": "cuda",
        "dtype": torch.bfloat16,
        "generator": generator,
    }
    qkv = torch.randn(4096, **options)
    q_weight = torch.randn(128, **options)
    k_weight = torch.randn(128, **options)
    angle = torch.randn(1, 1, 128, **options)
    cos, sin = angle.cos(), angle.sin()
    query = qkv.new_empty((16, 128))
    keys = qkv.new_zeros((8, 67, 128))
    values = torch.zeros_like(keys)
    position = torch.tensor([25], device="cuda")
    scale = 1e-6

    _prepare_qkv[(24,)](
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        query,
        keys,
        values,
        position,
        scale,
        scale,
        16,
        8,
        128,
        67,
        num_warps=1,
        enable_fp_fusion=False,
    )

    q, k, v = qkv.split((2048, 1024, 1024))
    q = F.rms_norm(q.view(1, 16, 1, 128), (128,), q_weight, scale)
    k = F.rms_norm(k.view(1, 8, 1, 128), (128,), k_weight, scale)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    expected_keys = torch.zeros_like(keys)
    expected_values = torch.zeros_like(values)
    expected_keys[:, 25] = k.view(8, 128)
    expected_values[:, 25] = v.view(8, 128)
    torch.testing.assert_close(query, q.view_as(query), rtol=0, atol=0)
    torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)


def test_prefill_rotary_matches_torch_bfloat16_and_its_output_layout() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import rotate_prefill_queries_and_keys
    from qwen3_asr_runtime.hf_qwen3_asr.modeling_qwen3_asr import apply_rotary_pos_emb

    options = {
        "device": "cuda",
        "dtype": torch.bfloat16,
        "generator": torch.Generator(device="cuda").manual_seed(63),
    }
    query = torch.randn(1, 307, 16, 128, **options)
    key = torch.randn(1, 307, 8, 128, **options)
    angle = torch.randn(1, 307, 128, **options)
    cos, sin = angle.cos(), angle.sin()
    expected = apply_rotary_pos_emb(
        query.transpose(1, 2), key.transpose(1, 2), cos, sin
    )
    actual = rotate_prefill_queries_and_keys(query, key, cos, sin)

    for result, reference in zip(actual, expected, strict=True):
        assert result.stride() == reference.stride()
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_decode_attention_replay_ignores_padding_and_stale_kv() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_text_decode import _DecodeAttention

    options = {
        "device": "cuda",
        "dtype": torch.bfloat16,
        "generator": torch.Generator(device="cuda").manual_seed(41),
    }
    heads, kv_heads, capacity, width = 16, 8, 897, 128
    query = torch.randn(heads, width, **options)
    keys = torch.randn(kv_heads, capacity, width, **options)
    values = torch.randn(kv_heads, capacity, width, **options)
    cache_keys = torch.empty_like(keys)
    cache_values = torch.empty_like(values)
    position = torch.zeros(1, dtype=torch.long, device="cuda")
    mask = torch.ones(capacity, dtype=torch.long, device="cuda")
    attention = _DecodeAttention(query, capacity, heads, width)

    def decode():
        return attention(query, cache_keys, cache_values, position, mask, width**-0.5)

    cache_keys.copy_(keys)
    cache_values.copy_(values)
    decode()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = decode()

    for length in (897, 273, 42, 64, 67, 1, 344):
        pad = length // 3
        valid_keys = keys[:, pad:length]
        valid_values = values[:, pad:length]
        cache_keys.fill_(float("nan"))
        cache_values.fill_(float("nan"))
        cache_keys[:, pad:length] = valid_keys
        cache_values[:, pad:length] = valid_values
        position.fill_(length - 1)
        mask.fill_(1)
        mask[:pad] = 0
        graph.replay()

        reference = (
            F.scaled_dot_product_attention(
                query[:, None].float(),
                valid_keys.repeat_interleave(2, dim=0).float(),
                valid_values.repeat_interleave(2, dim=0).float(),
            )
            .squeeze(1)
            .bfloat16()
        )
        torch.testing.assert_close(out, reference, atol=1e-4, rtol=0.008)
