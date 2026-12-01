from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_kv_layer_respects_strides_and_clears_a_shorter_request() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_kv_cache import copy_kv_layer

    keys = torch.rand(1, 7, 2, 8, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    values = torch.rand(1, 2, 7, 16, device="cuda", dtype=torch.bfloat16)[..., ::2]
    static_keys = torch.empty(1, 2, 11, 8, device="cuda", dtype=keys.dtype)
    static_values = torch.empty_like(static_keys)

    copy_kv_layer(keys, values, static_keys, static_values, 7)
    torch.testing.assert_close(static_keys[:, :, :7], keys, rtol=0, atol=0)
    torch.testing.assert_close(static_values[:, :, :7], values, rtol=0, atol=0)

    copy_kv_layer(keys, values, static_keys, static_values, 3)
    torch.testing.assert_close(static_keys[:, :, :3], keys[:, :, :3], rtol=0, atol=0)
    torch.testing.assert_close(
        static_values[:, :, :3], values[:, :, :3], rtol=0, atol=0
    )
    assert torch.count_nonzero(static_keys[:, :, 3:]).item() == 0
    assert torch.count_nonzero(static_values[:, :, 3:]).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_returns_original_kv_and_only_writes_the_prefilled_prefix() -> None:
    pytest.importorskip("triton")
    from transformers.cache_utils import StaticCache
    from qwen3_asr_runtime.cuda_kv_cache import copy_kv_layer
    from qwen3_asr_runtime.decode_runtime import _StaticPrefillCache
    from qwen3_asr_runtime.hf_qwen3_asr.configuration_qwen3_asr import (
        Qwen3ASRTextConfig,
    )

    cache = StaticCache(
        config=Qwen3ASRTextConfig(num_hidden_layers=2), max_cache_len=11
    )
    keys = torch.ones(1, 2, 7, 8, device="cuda", dtype=torch.bfloat16)
    values = 2 * keys
    cache.early_initialization(1, 2, 8, keys.dtype, keys.device)
    for layer in cache.layers:
        layer.keys.fill_(3)
        layer.values.fill_(4)
    prefill = _StaticPrefillCache(cache, copy_kv_layer)
    for idx in range(2):
        key_view, value_view = prefill.update(keys, values, idx)
        assert key_view is keys
        assert value_view is values

    for layer in cache.layers:
        torch.testing.assert_close(layer.keys[:, :, :7], keys)
        torch.testing.assert_close(layer.values[:, :, :7], values)
        assert torch.all(layer.keys[:, :, 7:] == 3)
        assert torch.all(layer.values[:, :, 7:] == 4)
