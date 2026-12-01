from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from .bf16_packing import restore_bf16_pair

_GROUP_WIDTH = 512
_PREFILL_ROWS = 8192


def pack_weight(weight: torch.Tensor) -> tuple[np.ndarray, ...]:
    words = weight.view(torch.int16).numpy().view(np.uint16).reshape(-1, _GROUP_WIDTH)
    half_width = _GROUP_WIDTH // 2
    mantissas = np.empty((len(words), half_width), dtype=np.uint16)
    exponents = np.empty((len(words), half_width), dtype=np.uint8)
    index = np.empty(len(words), dtype=np.int32)
    overflow = []
    packed_count = 0
    overflow_count = 0
    for start in range(0, len(words), 8192):
        groups = words[start : start + 8192]
        scale = (groups >> 7) & 255
        base = scale.min(axis=1)
        compact = scale.max(axis=1) - base < 16
        count = int(compact.sum())
        extra = len(groups) - count
        selected = groups[compact]
        bits = (selected & 127) | ((selected >> 8) & 128)
        offsets = scale[compact] - base[compact, None]
        target = slice(packed_count, packed_count + count)
        mantissas[target] = bits[:, ::2] | (bits[:, 1::2] << 8)
        exponents[target] = offsets[:, ::2] | (offsets[:, 1::2] << 4)
        mapping = index[start : start + len(groups)]
        mapping[compact] = (
            np.arange(target.start, target.stop, dtype=np.int32) << 8
        ) | base[compact]
        mapping[~compact] = -np.arange(
            overflow_count + 1, overflow_count + extra + 1, dtype=np.int32
        )
        if extra:
            overflow.append(groups[~compact])
        packed_count += count
        overflow_count += extra

    dense = (
        np.concatenate(overflow)
        if overflow
        else np.empty((0, _GROUP_WIDTH), dtype=np.uint16)
    )
    return (
        mantissas[:packed_count],
        exponents[:packed_count],
        dense.view(np.int32),
        index,
    )


@triton.jit
def _unpack(
    mantissas,
    exponents,
    dense,
    index,
    rows,
    group,
    pairs,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    PAIRS: tl.constexpr,
):
    valid = (rows >= 0) & (rows < ROWS)
    entry = tl.load(index + rows * GROUPS + group, valid, -1)
    packed = (entry >= 0) & valid
    ordinary = (entry < 0) & valid
    address = (entry[:, None] >> 8) * PAIRS + pairs[None, :]
    mantissa = tl.load(
        mantissas + address, packed[:, None], 0, eviction_policy="evict_first"
    ).to(tl.uint32)
    exponent = tl.load(
        exponents + address, packed[:, None], 0, eviction_policy="evict_first"
    ).to(tl.uint32)
    offset = (-entry[:, None] - 1) * PAIRS + pairs[None, :]
    raw = tl.load(dense + offset, ordinary[:, None], 0, eviction_policy="evict_first")
    restored = restore_bf16_pair(mantissa, exponent, (entry & 255)[:, None])
    return tl.where(packed[:, None], restored, raw.to(tl.uint32))


@triton.jit
def _project(
    inputs,
    mantissas,
    exponents,
    dense,
    index,
    output,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    PAIRS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    pairs = tl.arange(0, PAIRS)
    products = tl.zeros((BLOCK_ROWS, PAIRS), tl.float32)
    for group in range(GROUPS):
        words = _unpack(
            mantissas, exponents, dense, index, rows, group, pairs, ROWS, GROUPS, PAIRS
        )
        activations = tl.load(inputs + group * PAIRS + pairs).to(tl.uint32)
        left = (words << 16).to(tl.float32, bitcast=True)
        right = (words & 0xFFFF0000).to(tl.float32, bitcast=True)
        input_left = (activations << 16).to(tl.float32, bitcast=True)
        input_right = (activations & 0xFFFF0000).to(tl.float32, bitcast=True)
        products = tl.fma(left, input_left[None, :], products)
        products = tl.fma(right, input_right[None, :], products)
    tl.store(output + rows, tl.sum(products, axis=1), rows < ROWS)


@triton.jit(do_not_specialize=["tokens"])
def _project_prefill(
    inputs,
    mantissas,
    exponents,
    dense,
    index,
    output,
    tokens,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    PAIRS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    token = tl.arange(0, BM)
    inner = tl.arange(0, BK)
    local_pairs = tl.arange(0, BK // 2)
    tiles_per_group: tl.constexpr = PAIRS * 2 // BK
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(GROUPS * tiles_per_group):
        pairs = tile % tiles_per_group * (BK // 2) + local_pairs
        words = _unpack(
            mantissas,
            exponents,
            dense,
            index,
            rows,
            tile // tiles_per_group,
            pairs,
            ROWS,
            GROUPS,
            PAIRS,
        )
        lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        weight = tl.interleave(lo, hi)
        x = tl.load(
            inputs
            + (token[:, None] * (GROUPS * PAIRS * 2) + tile * BK + inner[None, :]),
            token[:, None] < tokens,
            0,
        )
        acc = tl.dot(x, tl.trans(weight), acc)
    tl.store(
        output + token[:, None] * ROWS + rows[None, :],
        acc,
        (token[:, None] < tokens) & (rows[None, :] < ROWS),
    )


@triton.jit(do_not_specialize=["length", "start"])
def _gather(
    ids,
    mantissas,
    exponents,
    dense,
    index,
    output,
    start,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    PAIRS: tl.constexpr,
    length,
    BLOCK_ROWS: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    if ids is None:
        rows = start + positions
    else:
        rows = tl.load(ids + positions, positions < length, ROWS).to(tl.int32)
    pairs = tl.arange(0, PAIRS)
    words = _unpack(
        mantissas, exponents, dense, index, rows, group, pairs, ROWS, GROUPS, PAIRS
    )
    offset = positions[:, None] * GROUPS * PAIRS + group * PAIRS + pairs[None, :]
    tl.store(output + offset, words, positions[:, None] < length)


class PackedVocabulary(torch.nn.Module):
    def __init__(
        self,
        weight_shape: torch.Size,
        arrays: tuple[np.ndarray, ...],
        device: torch.device,
        *,
        short_prefill: bool = False,
    ):
        super().__init__()
        self.out_features, self.in_features = weight_shape
        self.groups = self.in_features // _GROUP_WIDTH
        self.short_prefill = short_prefill
        for name, array in zip(
            ("mantissas", "exponents", "dense", "index"), arrays, strict=True
        ):
            self.register_buffer(
                name, torch.from_numpy(array).to(device), persistent=False
            )

    def _fields(self) -> tuple[torch.Tensor, ...]:
        return self.mantissas, self.exponents, self.dense, self.index

    def _gather_rows(
        self, output: torch.Tensor, *, ids: torch.Tensor | None = None, start: int = 0
    ) -> None:
        count = output.numel() // self.in_features
        _gather[(triton.cdiv(count, 4), self.groups)](
            ids,
            *self._fields(),
            output.view(torch.int32),
            start,
            self.out_features,
            self.groups,
            _GROUP_WIDTH // 2,
            count,
            4,
        )

    def embedding(self, ids: torch.Tensor) -> torch.Tensor:
        output = self.mantissas.new_empty(
            (*ids.shape, self.in_features), dtype=torch.bfloat16
        )
        self._gather_rows(output, ids=ids.contiguous())
        return output

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        flat = inputs.reshape(-1, self.in_features)
        output = flat.new_empty((len(flat), self.out_features))
        if len(flat) == 1:
            _project[(triton.cdiv(self.out_features, 4),)](
                flat.view(torch.int32),
                *self._fields(),
                output,
                self.out_features,
                self.groups,
                _GROUP_WIDTH // 2,
                4,
                num_warps=4,
            )
        elif self.short_prefill and len(flat) <= 16:
            _project_prefill[(triton.cdiv(self.out_features, 32),)](
                flat,
                *self._fields(),
                output,
                len(flat),
                self.out_features,
                self.groups,
                _GROUP_WIDTH // 2,
                16,
                32,
                128,
                num_warps=4,
                num_stages=3,
            )
        else:
            scratch = flat.new_empty(
                (min(_PREFILL_ROWS, self.out_features), self.in_features)
            )
            for start in range(0, self.out_features, len(scratch)):
                stop = min(start + len(scratch), self.out_features)
                weights = scratch[: stop - start]
                self._gather_rows(weights, start=start)
                torch.mm(flat, weights.T, out=output[:, start:stop])
        return output.view(*inputs.shape[:-1], self.out_features)


class PackedTokenEmbedding(torch.nn.Module):
    def __init__(self, vocabulary: PackedVocabulary):
        super().__init__()
        self.vocabulary = vocabulary
        self.num_embeddings = vocabulary.out_features
        self.embedding_dim = vocabulary.in_features

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(ids)


def pack_tied_vocabulary(
    thinker: torch.nn.Module, *, short_prefill: bool = False
) -> bool:
    head = thinker.lm_head
    embedding = thinker.model.embed_tokens
    if (
        type(head) is not torch.nn.Linear
        or type(embedding) is not torch.nn.Embedding
        or head.weight is not embedding.weight
        or head.weight.dtype != torch.bfloat16
        or head.bias is not None
        or tuple(head.weight.shape) != (151936, 2048)
    ):
        return False

    device = head.weight.device
    requires_grad = head.weight.requires_grad
    original_bytes = head.weight.nbytes
    cpu = head.weight.detach().cpu()
    arrays = pack_weight(cpu)
    minimum_saving = _PREFILL_ROWS * cpu.shape[-1] * cpu.element_size()
    if short_prefill:
        # Leave headroom for allocator blocks on the dedicated service stream.
        minimum_saving = max(minimum_saving, 128 << 20)
    if original_bytes - sum(array.nbytes for array in arrays) <= minimum_saving:
        return False

    head.weight = None
    embedding.weight = None
    torch.cuda.empty_cache()
    try:
        vocabulary = PackedVocabulary(
            cpu.shape, arrays, device, short_prefill=short_prefill
        )
        if short_prefill:
            with torch.inference_mode():
                vocabulary(
                    torch.zeros((6, cpu.shape[1]), dtype=cpu.dtype, device=device)
                )
    except torch.OutOfMemoryError:
        vocabulary = None
    if vocabulary is None:
        torch.cuda.empty_cache()
        weight = torch.nn.Parameter(cpu.to(device), requires_grad=requires_grad)
        head.weight = embedding.weight = weight
        return False

    thinker.lm_head = vocabulary
    thinker.model.embed_tokens = PackedTokenEmbedding(vocabulary)
    return True
