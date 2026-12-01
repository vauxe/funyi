from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("token_count", [3, 6, 17])
def test_packed_vocabulary_recovers_embedding_and_prefill_bits(
    token_count: int,
) -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_packed_vocabulary import PackedVocabulary, pack_weight

    generator = torch.Generator().manual_seed(41)
    mantissa = torch.randint(0, 128, (13, 2048), generator=generator, dtype=torch.int16)
    weight = (mantissa | (119 << 7)).view(torch.bfloat16)
    weight[0, 0] = 0
    arrays = pack_weight(weight)
    assert len(arrays[2]) == 1

    device = torch.device("cuda")
    vocabulary = PackedVocabulary(weight.shape, arrays, device)
    weight = weight.to(device)
    ids = torch.tensor([[12, 0, 6], [5, 3, 0]], device=device)
    recovered = vocabulary.embedding(ids)
    unpacked = torch.empty_like(weight[2:9])
    vocabulary._gather_rows(unpacked, start=2)

    torch.testing.assert_close(
        recovered.view(torch.int16), weight[ids].view(torch.int16)
    )
    torch.testing.assert_close(
        unpacked.view(torch.int16), weight[2:9].view(torch.int16)
    )
    inputs = recovered.flatten(0, 1).repeat(3, 1)[:token_count].contiguous()
    expected = torch.nn.functional.linear(inputs, weight)
    torch.testing.assert_close(vocabulary(inputs), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120 CUDA",
)
def test_short_prefill_reads_packed_and_unpacked_rows() -> None:
    pytest.importorskip("triton")
    from qwen3_asr_runtime.cuda_packed_vocabulary import PackedVocabulary, pack_weight

    generator = torch.Generator().manual_seed(53)
    magnitudes = torch.randint(1, 9, (35, 2048), generator=generator)
    signs = torch.randint(0, 2, magnitudes.shape, generator=generator) * 2 - 1
    weight = (magnitudes * signs).to(torch.bfloat16) / 32
    weight[0, 0] = 0
    arrays = pack_weight(weight)
    assert len(arrays[2]) == 1
    embedding = PackedVocabulary(
        weight.shape, arrays, torch.device("cuda"), short_prefill=True
    )
    inputs = weight[1:17].contiguous()
    device_inputs = inputs.cuda()
    for token_count in (2, 6, 16):
        expected = (inputs[:token_count].double() @ weight.T.double()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(
            embedding(device_inputs[:token_count]).cpu(), expected, rtol=0, atol=0
        )
