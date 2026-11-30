from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from threading import Lock
from types import MethodType

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from transformers import GenerationConfig, StaticCache
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
from transformers.generation.stopping_criteria import (
    EosTokenCriteria,
    MaxLengthCriteria,
)
from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import (
    ALL_ATTENTION_FUNCTIONS,
    HunYuanDenseV1ForCausalLM,
    apply_rotary_pos_emb,
)

from .fused_linears import _fuse_linears
from .quant_linears import W8A16Linear, _w8a16_gemv_kernel
from .translation_bf16_weights import PackedBF16Rows
from .translation_cuda_loop import DeviceDecodeLoop

PackedProjectionRows = tuple[
    PackedBF16Rows | None, PackedBF16Rows | None, PackedBF16Rows | None
]

_MAX_GRAPH_CONTEXT = 1024
_MAX_GRAPH_PROMPT = 512
_SMALL_PREFILL_SIZES = (32, 48, 64, 96)
_LOGGER = logging.getLogger(__name__)
_GREEDY_OPTIONS = {
    "do_sample": False,
    "use_cache": True,
    "cache_implementation": "static",
    "logits_to_keep": 1,
    "top_k": 50,
    "top_p": 1.0,
    "temperature": 1.0,
}
_GREEDY_KEYS = _GREEDY_OPTIONS.keys() | {
    "max_new_tokens",
    "repetition_penalty",
    "pad_token_id",
    "eos_token_id",
}
_GENERATION_DEFAULTS = vars(GenerationConfig())


@triton.jit
def _prefill_gemm(
    x,
    weight,
    scales,
    output,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    M_BLOCK: tl.constexpr,
    N_BLOCK: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    m = tl.program_id(0) * M_BLOCK + tl.arange(0, M_BLOCK)
    n = tl.program_id(1) * N_BLOCK + tl.arange(0, N_BLOCK)
    k = tl.arange(0, K_BLOCK)
    x_ptr = x + m[:, None] * K + k[None, :]
    weight_ptr = weight + n[None, :] * K + k[:, None]
    scale = tl.load(scales + n, n < N, 0).to(tl.bfloat16).to(tl.float32)
    accumulator = tl.zeros((M_BLOCK, N_BLOCK), tl.float32)
    for offset in range(0, K, K_BLOCK):
        a = tl.load(x_ptr + offset, (m[:, None] < rows) & (k[None, :] + offset < K), 0)
        b = tl.load(
            weight_ptr + offset, (n[None, :] < N) & (k[:, None] + offset < K), 0
        ).to(tl.float32)
        b = (b * scale[None, :]).to(tl.bfloat16)
        accumulator = tl.dot(a, b, accumulator)
    tl.store(
        output + m[:, None] * N + n[None, :],
        accumulator,
        (m[:, None] < rows) & (n[None, :] < N),
    )


@triton.jit
def _prefill_bf16_partials(
    x,
    weight,
    partials,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block_m: tl.constexpr = 32
    block_k: tl.constexpr = 64
    chunk: tl.constexpr = K // SPLITS
    rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(2)
    k = split * chunk + tl.arange(0, block_k)
    x_ptr = x + rows[:, None] * K + k[None, :]
    weight_ptr = weight + columns[None, :] * K + k[:, None]
    accumulator = tl.zeros((block_m, BLOCK_N), tl.float32)
    for offset in range(0, chunk, block_k):
        activations = tl.load(x_ptr + offset, rows[:, None] < M, 0)
        weights = tl.load(weight_ptr + offset)
        accumulator = tl.dot(activations, weights, accumulator)
    tl.store(
        partials + split * M * N + rows[:, None] * N + columns[None, :],
        accumulator,
        rows[:, None] < M,
    )


@triton.jit
def _reduce_prefill_partials(
    partials, offsets, valid, SPLITS: tl.constexpr, STRIDE: tl.constexpr
):
    tl.static_assert(SPLITS == 4 or SPLITS == 8)
    even = tl.load(partials + offsets, valid, 0) + tl.load(
        partials + 2 * STRIDE + offsets, valid, 0
    )
    odd = tl.load(partials + STRIDE + offsets, valid, 0) + tl.load(
        partials + 3 * STRIDE + offsets, valid, 0
    )
    # Match the original split-K FP32 addition order before rounding.
    if SPLITS == 8:
        even += tl.load(partials + 4 * STRIDE + offsets, valid, 0)
        odd += tl.load(partials + 5 * STRIDE + offsets, valid, 0)
        even += tl.load(partials + 6 * STRIDE + offsets, valid, 0)
        odd += tl.load(partials + 7 * STRIDE + offsets, valid, 0)
    return (even + odd).to(tl.bfloat16)


@triton.jit
def _rotary_qk_norm(
    x,
    weight,
    rows,
    valid,
    columns,
    c,
    s,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_NORM: tl.constexpr,
    SPLITS: tl.constexpr = 1,
    STRIDE: tl.constexpr = 0,
):
    offset = rows[:, None] * WIDTH
    rotated = ((columns + WIDTH // 2) % WIDTH)[None, :]
    if SPLITS > 1:
        raw = _reduce_prefill_partials(
            x, offset + columns[None, :], valid[:, None], SPLITS, STRIDE
        ).to(tl.float32)
        swapped = tl.gather(raw, tl.broadcast_to(rotated, raw.shape), axis=1)
    else:
        raw = tl.load(x + offset + columns[None, :], valid[:, None], 0).to(tl.float32)
        swapped = tl.load(x + offset + rotated, valid[:, None], 0).to(tl.float32)
    swapped = tl.where(columns[None, :] < WIDTH // 2, -swapped, swapped)
    a = (raw * c[None, :]).to(tl.bfloat16).to(tl.float32)
    b = (swapped * s[None, :]).to(tl.bfloat16).to(tl.float32)
    rotated = (a + b).to(tl.bfloat16).to(tl.float32)
    w = tl.load(weight + columns).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(rotated * rotated, axis=1) / WIDTH + EPS)
    normalized = rotated * inv_rms[:, None]
    if ROUND_NORM:
        normalized = normalized.to(tl.bfloat16).to(tl.float32)
    return (normalized * w[None, :]).to(tl.bfloat16)


@triton.jit
def _prefill_qkv(
    qkv,
    cos,
    sin,
    query_weight,
    key_weight,
    queries,
    keys,
    values,
    LENGTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    QUERY_EPS: tl.constexpr,
    KEY_EPS: tl.constexpr,
    ROUND_NORM: tl.constexpr,
    SPLITS: tl.constexpr = 1,
):
    stride: tl.constexpr = LENGTH * (HEADS + 2 * KV_HEADS) * WIDTH
    token = tl.program_id(0)
    head = tl.program_id(1)
    columns = tl.arange(0, WIDTH)
    phase = token * WIDTH + columns
    c = tl.load(cos + phase).to(tl.float32)
    s = tl.load(sin + phase).to(tl.float32)
    qkv = qkv + token * (HEADS + 2 * KV_HEADS) * WIDTH
    row = head + tl.arange(0, 1)
    if head < HEADS:
        q = _rotary_qk_norm(
            qkv,
            query_weight,
            row,
            row == head,
            columns,
            c,
            s,
            WIDTH,
            QUERY_EPS,
            ROUND_NORM,
            SPLITS,
            stride,
        )
        tl.store(
            queries + (head * LENGTH + token) * WIDTH + columns,
            tl.sum(q.to(tl.float32), 0),
        )
    else:
        k = _rotary_qk_norm(
            qkv,
            key_weight,
            row,
            row == head,
            columns,
            c,
            s,
            WIDTH,
            KEY_EPS,
            ROUND_NORM,
            SPLITS,
            stride,
        )
        value_offsets = (head + KV_HEADS) * WIDTH + columns
        if SPLITS > 1:
            v = tl.reshape(
                _reduce_prefill_partials(
                    qkv, value_offsets[None, :], True, SPLITS, stride
                ),
                (WIDTH,),
            )
        else:
            v = tl.load(qkv + value_offsets)
        offset = ((head - HEADS) * CAPACITY + token) * WIDTH + columns
        tl.store(keys + offset, tl.sum(k.to(tl.float32), 0))
        tl.store(values + offset, v)


@triton.jit
def _decode_attention_block(
    q,
    key,
    value,
    new_key,
    new_value,
    pos,
    kv_head,
    positions,
    width,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
):
    offsets = (kv_head * CAPACITY + positions[:, None]) * WIDTH + width[None, :]
    old = positions < pos
    visible = positions <= pos
    k = tl.load(key + offsets, old[:, None], 0)
    v = tl.load(value + offsets, old[:, None], 0)
    k = tl.where(positions[:, None] == pos, new_key[None, :], k)
    v = tl.where(positions[:, None] == pos, new_value[None, :], v)
    scores = tl.dot(q, tl.trans(k)) * SCALE
    return tl.where(visible[None, :], scores, -float("inf")), v


@triton.jit
def _decode_attention(
    qkv,
    cos,
    sin,
    query_weight,
    key_weight,
    key,
    value,
    position,
    output,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_NORM: tl.constexpr,
    PIPELINED: tl.constexpr = False,
):
    if PIPELINED:
        gdc_launch_dependents()
        gdc_wait()
    kv_head = tl.program_id(0)
    kv_heads: tl.constexpr = HEADS // GROUPS
    # The tensor-core dot needs at least 16 query rows.
    query_tile: tl.constexpr = 16
    query_indices = tl.arange(0, query_tile)
    query_rows = kv_head * GROUPS + query_indices
    width = tl.arange(0, WIDTH)
    pos = tl.load(position).to(tl.int32)
    c = tl.load(cos + width).to(tl.float32)
    s = tl.load(sin + width).to(tl.float32)
    q = _rotary_qk_norm(
        qkv,
        query_weight,
        query_rows,
        query_indices < GROUPS,
        width,
        c,
        s,
        WIDTH,
        EPS,
        ROUND_NORM,
    )
    single = tl.arange(0, 1)
    new_key = _rotary_qk_norm(
        qkv,
        key_weight,
        HEADS + kv_head + single,
        single == 0,
        width,
        c,
        s,
        WIDTH,
        EPS,
        ROUND_NORM,
    )
    new_key = tl.sum(new_key.to(tl.float32), axis=0).to(tl.bfloat16)
    new_value = tl.load(qkv + (HEADS + kv_heads + kv_head) * WIDTH + width)
    offset = (kv_head * CAPACITY + pos) * WIDTH + width
    tl.store(key + offset, new_key)
    tl.store(value + offset, new_value)

    tokens = tl.arange(0, BLOCK)
    scores, v = _decode_attention_block(
        q,
        key,
        value,
        new_key,
        new_value,
        pos,
        kv_head,
        tokens,
        width,
        CAPACITY,
        WIDTH,
        SCALE,
    )
    maximum = tl.max(scores, axis=1)
    probabilities = tl.exp(scores - maximum[:, None])
    total = tl.sum(probabilities, axis=1)
    accumulator = tl.dot(probabilities.to(tl.bfloat16), v)
    for start in range(BLOCK, pos + 1, BLOCK):
        scores, v = _decode_attention_block(
            q,
            key,
            value,
            new_key,
            new_value,
            pos,
            kv_head,
            start + tokens,
            width,
            CAPACITY,
            WIDTH,
            SCALE,
        )
        new_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        old_scale = tl.exp(maximum - new_maximum)
        probabilities = tl.exp(scores - new_maximum[:, None])
        total = total * old_scale + tl.sum(probabilities, axis=1)
        accumulator = tl.dot(
            probabilities.to(tl.bfloat16), v, accumulator * old_scale[:, None]
        )
        maximum = new_maximum
    tl.store(
        output + query_rows[:, None] * WIDTH + width[None, :],
        accumulator / total[:, None],
        (query_indices < GROUPS)[:, None],
    )


@triton.jit
def _projection_scores(
    x,
    w,
    scales,
    rows,
    n: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    acc = tl.zeros((BN,), tl.float32)
    initial_k = tl.arange(0, BK)
    for start in range(0, K, BK):
        k = start + initial_k
        act = tl.load(x + k, k < K, 0).to(tl.float32)
        weight = tl.load(
            w + rows[:, None] * K + k[None, :],
            (rows[:, None] < n) & (k[None, :] < K),
            0,
        ).to(tl.float32)
        acc += tl.sum(weight * act[None, :], axis=1)
    scale = tl.load(scales + rows, rows < n, 0)
    return (acc * scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _bf16_projection_scores(
    x,
    w,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PIPELINED: tl.constexpr = False,
):
    if PIPELINED:
        gdc_launch_dependents()
    offsets = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for start in range(0, K, BK):
        k = start + offsets
        weights = tl.load(
            w + rows[:, None] * K + k[None, :],
            (rows[:, None] < N) & (k[None, :] < K),
            0,
        ).to(tl.float32)
        # The first weight tile is independent of the upstream activations.
        if PIPELINED and start == 0:
            gdc_wait()
        activations = tl.load(x + k, k < K, 0).to(tl.float32)
        acc += weights * activations[None, :]
    return tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _bf16_gemv(
    x,
    weight,
    output,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PIPELINED: tl.constexpr = False,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    scores = _bf16_projection_scores(x, weight, rows, N, K, BN, BK, PIPELINED)
    tl.store(output + rows, scores, rows < N)


@triton.jit
def _gate_up_silu(
    x,
    w,
    scales,
    y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PIPELINED: tl.constexpr = False,
):
    start = tl.program_id(0) * BN
    rows = start + tl.arange(0, BN)
    if scales is None:
        lanes = tl.arange(0, BN * 2)
        pairs = start + lanes // 2 + (lanes % 2) * N
        projected = _bf16_projection_scores(
            x, w, pairs, 2 * N, K, BN * 2, BK, PIPELINED
        )
        gate, up = tl.split(tl.reshape(projected, (BN, 2)))
    else:
        gate = _projection_scores(x, w, scales, rows, N, K, BN, BK)
        up = _projection_scores(x, w, scales, rows + N, N * 2, K, BN, BK)
    activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(y + rows, activated * up, rows < N)


@triton.jit
def _prefill_gate_up_silu(
    x,
    weight,
    output,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
):
    block_m: tl.constexpr = 32
    block_n: tl.constexpr = 64
    block_k: tl.constexpr = 64
    rows = tl.program_id(1) * block_m + tl.arange(0, block_m)
    columns = tl.program_id(0) * block_n + tl.arange(0, block_n)
    k = tl.arange(0, block_k)
    x_ptr = x + rows[:, None] * K + k[None, :]
    weight_ptr = weight + columns[None, :] * K + k[:, None]
    gate = tl.zeros((block_m, block_n), tl.float32)
    up = tl.zeros((block_m, block_n), tl.float32)
    for offset in range(0, K, block_k):
        activations = tl.load(x_ptr + offset, rows[:, None] < M, 0)
        gate = tl.dot(activations, tl.load(weight_ptr + offset), gate)
        up = tl.dot(activations, tl.load(weight_ptr + N * K + offset), up)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(
        output + rows[:, None] * N + columns[None, :], activated * up, rows[:, None] < M
    )


@triton.jit
def _lm_head_maxima(
    x,
    w,
    scales,
    seen,
    out_score,
    out_id,
    N: tl.constexpr,
    K: tl.constexpr,
    PENALTY: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PIPELINED: tl.constexpr = False,
):
    tile = tl.program_id(0)
    local = tl.arange(0, BN)
    ids = tile * BN + local
    if scales is None:
        score = _bf16_projection_scores(x, w, ids, N, K, BN, BK, PIPELINED)
    else:
        score = _projection_scores(x, w, scales, ids, N, K, BN, BK)
    repeat = tl.load(seen + ids, ids < N, 0)
    adjusted = tl.where(score < 0, score * PENALTY, score / PENALTY)
    score = tl.where(ids < N, tl.where(repeat, adjusted, score), -float("inf"))
    best = tl.argmax(score, axis=0, tie_break_left=True)
    tl.store(out_score + tile, tl.max(score, axis=0))
    tl.store(out_id + tile, tile * BN + best)


@triton.jit
def _apply_rms(
    x, scale, WIDTH: tl.constexpr, EPS: tl.constexpr, ROUND_NORM: tl.constexpr
):
    norm = x * tl.rsqrt(tl.sum(x * x) / WIDTH + EPS)
    if ROUND_NORM:
        norm = norm.to(tl.bfloat16).to(tl.float32)
    return norm * scale


@triton.jit
def _residual_rms(
    hidden,
    update,
    weight,
    last_index,
    normalized,
    residual,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_NORM: tl.constexpr,
    ADD_UPDATE: tl.constexpr,
    SAVE_RESIDUAL: tl.constexpr,
    PIPELINED: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_STRIDE: tl.constexpr,
    PREFILL_LENGTH: tl.constexpr,
):
    columns = tl.arange(0, WIDTH)
    scale = tl.load(weight + columns).to(tl.float32)
    if PIPELINED:
        gdc_launch_dependents()
        gdc_wait()
    row = tl.program_id(0)
    if PREFILL_LENGTH:
        row = row * PREFILL_LENGTH + tl.load(last_index).to(tl.int32)
    offsets = row * WIDTH + columns
    output_offsets = tl.program_id(0) * WIDTH + columns
    x = tl.load(hidden + offsets).to(tl.float32)
    if ADD_UPDATE:
        if SPLITS > 1:
            delta = _reduce_prefill_partials(
                update, offsets, True, SPLITS, SPLIT_STRIDE
            ).to(tl.float32)
        else:
            delta = tl.load(update + offsets).to(tl.float32)
        x = (x + delta).to(tl.bfloat16).to(tl.float32)
    if SAVE_RESIDUAL:
        tl.store(residual + output_offsets, x)
    tl.store(normalized + output_offsets, _apply_rms(x, scale, WIDTH, EPS, ROUND_NORM))


@triton.jit
def _decode_input_lookup(
    embedding,
    token,
    position,
    cos,
    sin,
    weight,
    hidden,
    normalized,
    cos_row,
    sin_row,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_NORM: tl.constexpr,
):
    gdc_launch_dependents()
    columns = tl.arange(0, WIDTH)
    scale = tl.load(weight + columns).to(tl.float32)
    gdc_wait()
    phase = tl.arange(0, HEAD_DIM)
    pos = tl.load(position).to(tl.int32)
    tl.store(cos_row + phase, tl.load(cos + pos * HEAD_DIM + phase))
    tl.store(sin_row + phase, tl.load(sin + pos * HEAD_DIM + phase))
    index = tl.load(token).to(tl.int32)
    x = tl.load(embedding + index * WIDTH + columns).to(tl.float32)
    tl.store(hidden + columns, x)
    tl.store(normalized + columns, _apply_rms(x, scale, WIDTH, EPS, ROUND_NORM))


def _lookup_decode_inputs(base, tokens, position, cos, sin):
    weights = base.embed_tokens.weight
    hidden = weights.new_empty((*tokens.shape, weights.shape[-1]))
    inputs = torch.empty_like(hidden)
    cos_row = cos.new_empty((1, 1, cos.shape[-1]))
    sin_row = torch.empty_like(cos_row)
    layer = base.layers[0]
    norm = layer.input_layernorm
    _decode_input_lookup[(1,)](
        weights,
        tokens,
        position,
        cos,
        sin,
        norm.weight,
        hidden,
        inputs,
        cos_row,
        sin_row,
        weights.shape[-1],
        cos.shape[-1],
        norm.variance_epsilon,
        layer.self_attn.round_qk_norm,
        launch_pdl=True,
    )
    return hidden, inputs, (cos_row, sin_row)


@triton.jit
def _finish_decode_token(
    scores,
    indices,
    position,
    previous_position,
    seen,
    token,
    results,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    candidates = tl.load(scores + offsets, offsets < TILES, -float("inf"))
    best = tl.argmax(candidates, axis=0, tie_break_left=True)
    chosen = tl.load(indices + best)
    index = tl.load(previous_position) + 1
    tl.store(position, index)
    tl.store(token, chosen)
    tl.store(results + index, chosen)
    tl.store(seen + chosen, True)


def _normalize_residual(
    norm,
    hidden: torch.Tensor,
    update: torch.Tensor | None,
    *,
    round_norm: bool,
    keep_residual: bool = False,
    pipelined: bool = False,
    split_update: bool = False,
    last_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = torch.empty_like(hidden if last_index is None else hidden[:, :1])
    residual = torch.empty_like(normalized) if keep_residual else hidden
    splits = update.shape[0] if split_update and update is not None else 1
    width = hidden.shape[-1]
    _residual_rms[(normalized.numel() // width,)](
        hidden,
        update,
        norm.weight,
        last_index,
        normalized,
        residual,
        width,
        norm.variance_epsilon,
        round_norm,
        update is not None,
        keep_residual,
        pipelined,
        splits,
        hidden.numel() if splits > 1 else 0,
        hidden.shape[-2] if last_index is not None else 0,
        launch_pdl=pipelined,
    )
    return normalized, residual


class _HunyuanInt8Linear(W8A16Linear):
    def __init__(self, linear: torch.nn.Linear):
        super().__init__(linear, prefill_gemm="cublas")
        if self.in_features == 6144:
            self.block_n, self.block_k, self.warps = 4, 2048, 8
        elif self.out_features <= 4096:
            self.block_n, self.block_k, self.warps = 4, 1024, 8
        elif self.out_features <= 12288:
            self.block_n, self.block_k, self.warps = 16, 512, 4
        else:
            self.block_n, self.block_k, self.warps = 4, 512, 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.numel() // self.in_features
        n, k = self.out_features, self.in_features
        output = torch.empty((rows, n), dtype=x.dtype, device=x.device)
        if rows == 1:
            _w8a16_gemv_kernel[(triton.cdiv(n, self.block_n),)](
                x,
                self.weight_q,
                self.scales,
                output,
                k,
                n,
                BLOCK_N=self.block_n,
                BLOCK_K=self.block_k,
                num_warps=self.warps,
            )
        else:
            _prefill_gemm[(triton.cdiv(rows, 32), triton.cdiv(n, 64))](
                x.contiguous(),
                self.weight_q,
                self.scales,
                output,
                rows,
                k,
                n,
                32,
                64,
                128,
            )
        return output.view(*x.shape[:-1], n)


def supports_hunyuan_cuda(model, device: torch.device) -> bool:
    config = getattr(model, "config", None)
    return (
        device.type == "cuda"
        and type(model) is HunYuanDenseV1ForCausalLM
        and model.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(device) == (12, 0)
        and all(p.device == device for p in model.parameters())
        and config.hidden_size == 2048
        and config.intermediate_size == 6144
        and config.head_dim == 128
        and config.num_attention_heads == 16
        and config.num_key_value_heads == 4
        and config.hidden_act == "silu"
        and not config.attention_bias
        and not config.mlp_bias
    )


def _attention(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    cache_position=None,
    hymt_prefill=False,
    hymt_decode=False,
    hymt_pipelined=False,
    hymt_small_prefill=False,
    hymt_qkv_rows: PackedBF16Rows | None = None,
    hymt_output_rows: PackedBF16Rows | None = None,
    **kwargs,
):
    def project(linear, inputs, packed_rows):
        if hymt_pipelined:
            return _bf16_linear(linear, inputs, pipelined=True, packed_rows=packed_rows)
        if hymt_small_prefill:
            return _prefill_bf16_split_k(linear, inputs)
        return linear(inputs)

    qkv = project(self.qkv_proj, hidden_states, hymt_qkv_rows)
    cos, sin = position_embeddings
    if hymt_decode:
        layer = past_key_values.layers[self.layer_idx]
        output = torch.empty_like(hidden_states)
        _decode_attention[(self.config.num_key_value_heads,)](
            qkv,
            cos,
            sin,
            self.query_layernorm.weight,
            self.key_layernorm.weight,
            layer.keys,
            layer.values,
            cache_position,
            output,
            layer.keys.shape[2],
            self.head_dim,
            self.num_key_value_groups,
            self.config.num_attention_heads,
            self.scaling,
            self.query_layernorm.variance_epsilon,
            64,
            self.round_qk_norm,
            hymt_pipelined,
            launch_pdl=hymt_pipelined,
            num_stages=1,
            num_warps=8,
        )
        return project(self.o_proj, output, hymt_output_rows), None

    shape = hidden_states.shape[:-1]
    if hymt_prefill:
        # Captured prefill writes consecutive cache positions starting at zero.
        length = shape[-1]
        heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        layer = past_key_values.layers[self.layer_idx]
        q = hidden_states.new_empty((1, heads, length, self.head_dim))
        _prefill_qkv[(length, heads + kv_heads)](
            qkv,
            cos,
            sin,
            self.query_layernorm.weight,
            self.key_layernorm.weight,
            q,
            layer.keys,
            layer.values,
            length,
            layer.keys.shape[2],
            self.head_dim,
            heads,
            kv_heads,
            self.query_layernorm.variance_epsilon,
            self.key_layernorm.variance_epsilon,
            self.round_qk_norm,
            qkv.shape[0] if hymt_small_prefill else 1,
            num_warps=1,
        )
        k, v = layer.keys[:, :, :length], layer.values[:, :, :length]
        attention_mask = None
        kwargs["is_causal"] = True
    else:
        q, k, v = qkv.split(self.projection_sizes, dim=-1)
        q = q.view(*shape, -1, self.head_dim).transpose(1, 2)
        k = k.view(*shape, -1, self.head_dim).transpose(1, 2)
        v = v.view(*shape, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q = self.query_layernorm(q)
        k = self.key_layernorm(k)
        if past_key_values is not None:
            k, v = past_key_values.update(
                k,
                v,
                self.layer_idx,
                {"sin": sin, "cos": cos, "cache_position": cache_position},
            )
    attention = ALL_ATTENTION_FUNCTIONS["sdpa"]
    output, weights = attention(
        self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling, **kwargs
    )
    return project(
        self.o_proj, output.reshape(*shape, -1).contiguous(), hymt_output_rows
    ), weights


def _mlp(
    self,
    inputs,
    *,
    hymt_pipelined=False,
    hymt_small_prefill=False,
    hymt_gate_rows: PackedBF16Rows | None = None,
    hymt_down_rows: PackedBF16Rows | None = None,
):
    projection = self.gate_up_proj
    if hymt_gate_rows is not None:
        activated = hymt_gate_rows.gate_up(inputs, projection.weight)
        return _bf16_linear(
            self.down_proj, activated, pipelined=True, packed_rows=hymt_down_rows
        )
    n, k = self.intermediate_size, projection.in_features
    if inputs.numel() == k:
        if isinstance(projection, _HunyuanInt8Linear):
            weight, scales = projection.weight_q, projection.scales
            block_n, block_k = 8, 512
        else:
            weight, scales = projection.weight, None
            block_n, block_k = 4, 1024
        activated = inputs.new_empty((*inputs.shape[:-1], n))
        _gate_up_silu[(triton.cdiv(n, block_n),)](
            inputs,
            weight,
            scales,
            activated,
            n,
            k,
            block_n,
            block_k,
            hymt_pipelined,
            launch_pdl=hymt_pipelined,
        )
    elif hymt_small_prefill:
        activated = _prefill_bf16_gate_up(projection, inputs)
        return _prefill_bf16_split_k(self.down_proj, activated)
    else:
        gate, up = projection(inputs).chunk(2, dim=-1)
        activated = self.act_fn(gate) * up
    if hymt_pipelined:
        return _bf16_linear(
            self.down_proj, activated, pipelined=True, packed_rows=hymt_down_rows
        )
    return self.down_proj(activated)


def _bf16_linear(
    self,
    inputs: torch.Tensor,
    *,
    pipelined: bool = False,
    packed_rows: PackedBF16Rows | None = None,
) -> torch.Tensor:
    if packed_rows is not None:
        return packed_rows.project(inputs, self.weight)
    n, k = self.out_features, self.in_features
    if inputs.numel() != k:
        return torch.nn.functional.linear(inputs, self.weight)
    block_n, block_k, warps = (8, 2048, 8) if k == 6144 else (4, 256, 4)
    output = inputs.new_empty((*inputs.shape[:-1], n))
    _bf16_gemv[(triton.cdiv(n, block_n),)](
        inputs.contiguous(),
        self.weight,
        output,
        n,
        k,
        block_n,
        block_k,
        pipelined,
        launch_pdl=pipelined,
        num_warps=warps,
    )
    return output


def _prefill_bf16_gate_up(linear, inputs, *, warmup=False) -> torch.Tensor:
    n, k = linear.out_features // 2, linear.in_features
    rows = inputs.shape[-2]
    activated = inputs.new_empty((*inputs.shape[:-1], n))
    _prefill_gate_up_silu.run(
        inputs,
        linear.weight,
        activated,
        rows,
        n,
        k,
        grid=(n // 64, triton.cdiv(rows, 32)),
        warmup=warmup,
        num_stages=3,
    )
    return activated


def _prefill_bf16_split_k(
    linear, inputs: torch.Tensor, *, warmup=False
) -> torch.Tensor:
    n, k = linear.out_features, linear.in_features
    rows = inputs.shape[-2]
    block_n, splits = (64, 8) if k == 6144 else (32, 4)
    partials = inputs.new_empty((splits, rows, n), dtype=torch.float32)
    _prefill_bf16_partials.run(
        inputs,
        linear.weight,
        partials,
        rows,
        n,
        k,
        splits,
        block_n,
        grid=(triton.cdiv(rows, 32), n // block_n, splits),
        warmup=warmup,
        num_stages=3,
    )
    return partials


def _warm_prefill_linears(model, size: int) -> None:
    layer = model.model.layers[0]

    def compile_linears(run, *linears):
        with torch.cuda.device(model.device):
            for linear in linears:
                inputs = linear.weight.new_empty((1, size, linear.in_features))
                run(linear, inputs, warmup=True)

    with ThreadPoolExecutor(max_workers=3) as compiler:
        futures = (
            compiler.submit(
                compile_linears,
                _prefill_bf16_split_k,
                layer.self_attn.qkv_proj,
                layer.self_attn.o_proj,
            ),
            compiler.submit(
                compile_linears, _prefill_bf16_split_k, layer.mlp.down_proj
            ),
            compiler.submit(
                compile_linears, _prefill_bf16_gate_up, layer.mlp.gate_up_proj
            ),
        )
        for future in futures:
            future.result()


def patch_hunyuan_cuda_linears(model, *, w8a16: bool, fused_rmsnorm: bool) -> int:
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        qkv = (attn.q_proj, attn.k_proj, attn.v_proj)
        attn.projection_sizes = tuple(linear.out_features for linear in qkv)
        attn.qkv_proj = _fuse_linears(*qkv)
        del attn.q_proj, attn.k_proj, attn.v_proj
        attn.round_qk_norm = not fused_rmsnorm
        attn.forward = MethodType(_attention, attn)
        mlp.gate_up_proj = _fuse_linears(mlp.gate_proj, mlp.up_proj)
        del mlp.gate_proj, mlp.up_proj
        mlp.forward = MethodType(_mlp, mlp)
        if w8a16:
            attn.qkv_proj = _HunyuanInt8Linear(attn.qkv_proj)
            attn.o_proj = _HunyuanInt8Linear(attn.o_proj)
            mlp.gate_up_proj = _HunyuanInt8Linear(mlp.gate_up_proj)
            mlp.down_proj = _HunyuanInt8Linear(mlp.down_proj)
        else:
            for projection in (attn.qkv_proj, attn.o_proj, mlp.down_proj):
                projection.forward = MethodType(_bf16_linear, projection)
    if not w8a16:
        return 0
    model.lm_head = _HunyuanInt8Linear(model.lm_head)
    return 4 * len(model.model.layers) + 1


def _capture(
    device: torch.device, step: Callable[[], None], *, keep_graph: bool = False
) -> torch.cuda.CUDAGraph:
    with torch.cuda.device(device):
        caller_stream = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller_stream)
        graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
        with torch.cuda.stream(stream):
            try:
                step()
            finally:
                caller_stream.wait_stream(stream)
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                step()
            finally:
                graph.capture_end()
        return graph


class _DecodeGraph:
    def __init__(
        self,
        model,
        capacity: int,
        penalty: float,
        *,
        packed_head: PackedBF16Rows | None = None,
        packed_gates: tuple[PackedBF16Rows | None, ...] | None = None,
        packed_projections: tuple[PackedProjectionRows, ...] | None = None,
    ):
        self.model = model
        self.device = model.device
        self.penalty = penalty
        self.packed_head = packed_head
        self.packed_gates = packed_gates
        self.packed_projections = packed_projections
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.cache.early_initialization(
            batch_size=1,
            num_heads=model.config.num_key_value_heads,
            head_dim=model.config.head_dim,
            dtype=model.dtype,
            device=self.device,
        )
        self.offsets = torch.arange(capacity, device=self.device)
        self.results = torch.empty((1, capacity), device=self.device, dtype=torch.long)
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.seen = torch.zeros(
            (1, model.config.vocab_size), device=self.device, dtype=torch.bool
        )
        self.prefill_graphs = {}
        base = model.model
        self.rotary = None
        if base.rotary_emb.rope_type == "default":
            anchor = base.embed_tokens(self.token)
            self.rotary = base.rotary_emb(anchor, self.offsets[None, :])
            self._step = self._decode_step
        else:
            self._step = torch.compile(
                self._model_decode_step, fullgraph=True, dynamic=False
            )
        use_device_loop = (
            self.rotary is not None
            and packed_head is not None
            and DeviceDecodeLoop.available()
        )
        self.decode_graph = _capture(
            self.device, self._step, keep_graph=use_device_loop
        )
        self.device_loop = (
            DeviceDecodeLoop.create(self.decode_graph, self.position, self.token)
            if use_device_loop
            else None
        )

    def _select(self, logits: torch.Tensor) -> torch.Tensor:
        scores = logits.view(-1).float()
        if self.penalty != 1.0:
            adjusted = torch.where(
                scores < 0.0, scores * self.penalty, scores / self.penalty
            )
            scores = torch.where(self.seen.view(-1), adjusted, scores)
        return scores.argmax().view(1)

    def _save_token(self, token: torch.Tensor) -> None:
        token = token.view(1, 1)
        self.token.copy_(token)
        self.results.index_copy_(1, self.position, token)
        self.seen.scatter_(1, token, True)

    def _hidden_pass(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        last_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = self.model.model
        prefill = last_index is not None
        bf16 = not isinstance(self.model.lm_head, _HunyuanInt8Linear)
        pipelined = not prefill and bf16
        small_prefill = prefill and bf16 and tokens.shape[-1] in _SMALL_PREFILL_SIZES
        cos, sin = self.rotary
        hidden = None if pipelined else base.embed_tokens(tokens)
        first_inputs = None
        if prefill:
            size = tokens.shape[-1]
            phases = cos[:, :size], sin[:, :size]
        elif pipelined:
            hidden, first_inputs, phases = _lookup_decode_inputs(
                base, tokens, positions, cos, sin
            )
        else:
            phases = cos.index_select(1, positions), sin.index_select(1, positions)
        round_norm = base.layers[0].self_attn.round_qk_norm
        update = None
        for index, layer in enumerate(base.layers[: base.config.num_hidden_layers]):
            qkv_rows, output_rows, down_rows = (
                self.packed_projections[index]
                if pipelined and self.packed_projections is not None
                else (None, None, None)
            )
            if first_inputs is not None and index == 0:
                inputs, residual = first_inputs, hidden
            else:
                inputs, residual = _normalize_residual(
                    layer.input_layernorm,
                    hidden,
                    update,
                    round_norm=round_norm,
                    keep_residual=update is not None,
                    pipelined=pipelined,
                    split_update=small_prefill,
                )
            attended, _ = layer.self_attn(
                inputs,
                phases,
                None,
                self.cache,
                positions,
                hymt_prefill=prefill,
                hymt_decode=not prefill,
                hymt_pipelined=pipelined,
                hymt_small_prefill=small_prefill,
                hymt_qkv_rows=qkv_rows,
                hymt_output_rows=output_rows,
            )
            inputs, hidden = _normalize_residual(
                layer.post_attention_layernorm,
                residual,
                attended,
                round_norm=round_norm,
                keep_residual=True,
                pipelined=pipelined,
                split_update=small_prefill,
            )
            update = layer.mlp(
                inputs,
                hymt_pipelined=pipelined,
                hymt_small_prefill=small_prefill,
                hymt_gate_rows=(
                    self.packed_gates[index]
                    if pipelined and self.packed_gates is not None
                    else None
                ),
                hymt_down_rows=down_rows,
            )
        if last_index is not None and not small_prefill:
            hidden = hidden.index_select(1, last_index)
            update = update.index_select(1, last_index)
        hidden, _ = _normalize_residual(
            base.norm,
            hidden,
            update,
            round_norm=round_norm,
            pipelined=pipelined,
            split_update=small_prefill,
            last_index=last_index if small_prefill else None,
        )
        return hidden

    def _decode_step(self) -> None:
        hidden = self._hidden_pass(self.token, self.position)
        self._store_decode_token(hidden, self.position)

    def _store_decode_token(
        self, hidden: torch.Tensor, previous_position: torch.Tensor
    ) -> None:
        scores, indices = self._decode_candidates(hidden)
        _finish_decode_token[(1,)](
            scores,
            indices,
            self.position,
            previous_position,
            self.seen,
            self.token,
            self.results,
            scores.numel(),
            triton.next_power_of_2(scores.numel()),
        )

    def _model_decode_step(self) -> None:
        hidden = self.model.model(
            input_ids=self.token,
            cache_position=self.position,
            attention_mask=(self.offsets <= self.position).view(1, 1, 1, -1),
            past_key_values=self.cache,
            use_cache=True,
            hymt_decode=True,
        ).last_hidden_state
        scores, indices = self._decode_candidates(hidden)
        token = indices.index_select(0, scores.argmax().view(1))
        self.position.add_(1)
        self._save_token(token)

    def _decode_candidates(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head = self.model.lm_head
        if self.packed_head is not None:
            return self.packed_head.candidates(
                hidden, head.weight, self.seen, self.penalty
            )
        pipelined = False
        if isinstance(head, _HunyuanInt8Linear):
            weight, scales, block_k = head.weight_q, head.scales, 512
        else:
            weight, scales, block_k = head.weight, None, 2048
            pipelined = self.rotary is not None
        tiles = triton.cdiv(head.out_features, 16)
        scores = torch.empty(tiles, dtype=torch.float32, device=self.device)
        indices = torch.empty(tiles, dtype=torch.int64, device=self.device)
        _lm_head_maxima[(tiles,)](
            hidden,
            weight,
            scales,
            self.seen,
            scores,
            indices,
            head.out_features,
            head.in_features,
            self.penalty,
            16,
            block_k,
            pipelined,
            launch_pdl=pipelined,
        )
        return scores, indices

    def _capture_prefill(self, size: int):
        tokens = torch.zeros((1, size), device=self.device, dtype=torch.long)
        last_index = torch.zeros_like(self.position)
        positions = self.offsets[:size]
        small_bf16 = (
            self.rotary is not None
            and not isinstance(self.model.lm_head, _HunyuanInt8Linear)
            and size in _SMALL_PREFILL_SIZES
        )
        if small_bf16 and not any(
            bucket in self.prefill_graphs for bucket in _SMALL_PREFILL_SIZES
        ):
            _warm_prefill_linears(self.model, size)

        def prefill_step():
            self.seen.zero_()
            self.seen.scatter_(1, tokens, True)
            if self.rotary is not None:
                hidden = self._hidden_pass(tokens, positions, last_index)
                if small_bf16:
                    self._store_decode_token(hidden, last_index)
                    return
                logits = self.model.lm_head(hidden)
            else:
                mask = (positions[None, :] <= positions[:, None]).view(1, 1, size, size)
                logits = self.model(
                    input_ids=tokens,
                    cache_position=positions,
                    attention_mask=mask,
                    past_key_values=self.cache,
                    use_cache=True,
                    logits_to_keep=last_index,
                    hymt_prefill=True,
                ).logits
            torch.add(last_index, 1, out=self.position)
            self._save_token(self._select(logits))

        return tokens, last_index, _capture(self.device, prefill_step)

    def generate(self, input_ids: torch.Tensor, count: int, eos: int) -> torch.Tensor:
        length = input_ids.shape[-1]
        size = max(32, 1 << (length - 1).bit_length())
        midpoint = size * 3 // 4
        if size > 32 and length <= midpoint:
            size = midpoint
        if size not in self.prefill_graphs:
            self.prefill_graphs[size] = self._capture_prefill(size)
        tokens, last_index, graph = self.prefill_graphs[size]
        tokens[:, :length].copy_(input_ids, non_blocking=True)
        # The padding is masked during decode and adds no new token to the penalty set.
        if length < size:
            if input_ids.device.type == "cpu":
                tokens[:, length:].fill_(input_ids[0, 0].item())
            else:
                tokens[:, length:].copy_(input_ids[:, :1].expand(-1, size - length))
        last_index.fill_(length - 1)
        graph.replay()

        if count > 1 and self.device_loop is not None:
            last = self.device_loop.run(length + count - 1, eos)
            return self.results[:, length : last + 1].cpu()

        generated = 1
        while generated < count and int(self.token.item()) != eos:
            self.decode_graph.replay()
            generated += 1
        return self.results[:, length : length + generated].cpu()


class HunyuanCudaDecoder:
    def __init__(self, model, penalty: float):
        self.model = model
        self.penalty = penalty
        self.graphs: dict[int, _DecodeGraph] = {}
        self.lock = Lock()

    @cached_property
    def _packed_head(self) -> PackedBF16Rows | None:
        if (
            isinstance(self.model.lm_head, _HunyuanInt8Linear)
            or self.model.model.rotary_emb.rope_type != "default"
        ):
            return None
        with torch.cuda.device(self.model.device):
            return PackedBF16Rows.try_pack_many(
                (self.model.lm_head.weight,), column_groups=4
            )[0]

    @cached_property
    def _packed_gates(self) -> tuple[PackedBF16Rows | None, ...] | None:
        if self._packed_head is None:
            return None
        weights = tuple(
            layer.mlp.gate_up_proj.weight for layer in self.model.model.layers
        )
        with torch.cuda.device(self.model.device):
            packed = PackedBF16Rows.try_pack_many(
                weights, column_groups=4, order_full_rows=True
            )
        return packed if any(packed) else None

    @cached_property
    def _packed_projections(self) -> tuple[PackedProjectionRows, ...] | None:
        if self._packed_head is None:
            return None
        layers = self.model.model.layers
        with torch.cuda.device(self.model.device):
            qkv = PackedBF16Rows.try_pack_many(
                tuple(layer.self_attn.qkv_proj.weight for layer in layers),
                separate_dense_rows=True,
            )
            output = PackedBF16Rows.try_pack_many(
                tuple(layer.self_attn.o_proj.weight for layer in layers),
                separate_dense_rows=True,
            )
            down = PackedBF16Rows.try_pack_many(
                tuple(layer.mlp.down_proj.weight for layer in layers),
                column_groups=6,
                order_full_rows=True,
            )
        return (
            tuple(zip(qkv, output, down, strict=True))
            if any(qkv + output + down)
            else None
        )

    def try_generate_greedy(
        self,
        input_ids: torch.Tensor,
        options: dict[str, object],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if options.keys() != _GREEDY_KEYS or any(
            type(options[name]) is not type(value) or options[name] != value
            for name, value in _GREEDY_OPTIONS.items()
        ):
            return None
        count = options["max_new_tokens"]
        pad = options["pad_token_id"]
        eos = options["eos_token_id"]
        penalty = options["repetition_penalty"]
        if (
            type(count) is not int
            or type(pad) is not int
            or type(eos) is not int
            or type(penalty) is not float
            or penalty != self.penalty
            or penalty <= 0
        ):
            return None
        capacity = self._graph_capacity(input_ids, count)
        if capacity is None or input_ids.shape[0] != 1:
            return None

        config = self.model.generation_config
        if type(config) is not GenerationConfig or config._from_model_config:
            return None
        # Honor checkpoint-specific generation settings through Transformers.
        for name, value in vars(config).items():
            if (
                name in options
                or name.startswith("_")
                or name
                in {
                    "bos_token_id",
                    "transformers_version",
                }
            ):
                continue
            default = _GENERATION_DEFAULTS.get(name)
            if type(value) is not type(default) or value != default:
                return None
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape or not bool(
                attention_mask.all().item()
            ):
                return None
        elif pad != eos and bool(input_ids.eq(pad).any().item()):
            return None
        return self._generate(input_ids, count, eos, capacity)

    def try_generate(
        self,
        input_ids,
        logits_processor,
        stopping_criteria,
        generation_config,
        attention_mask,
    ) -> torch.Tensor | None:
        length = input_ids.shape[-1]
        count = int(generation_config.max_length) - length
        capacity = self._graph_capacity(input_ids, count)
        if (
            input_ids.shape[0] != 1
            or capacity is None
            or generation_config.do_sample
            or generation_config.disable_compile
        ):
            return None
        if self.penalty == 1.0:
            if logits_processor:
                return None
        else:
            if len(logits_processor) != 1:
                return None
            processor = logits_processor[0]
            if (
                type(processor) is not RepetitionPenaltyLogitsProcessor
                or processor.penalty != self.penalty
                or processor.prompt_ignore_length
            ):
                return None
        if len(stopping_criteria) != 2:
            return None
        limit, stop = stopping_criteria
        if (
            type(limit) is not MaxLengthCriteria
            or type(stop) is not EosTokenCriteria
            or limit.max_length != generation_config.max_length
        ):
            return None
        if stop.eos_token_id.numel() != 1:
            return None
        if attention_mask is not None and (
            attention_mask.shape != input_ids.shape
            or not bool(attention_mask.all().item())
        ):
            return None

        eos = int(stop.eos_token_id.item())
        generated = self._generate(input_ids, count, eos, capacity)
        return torch.cat((input_ids.cpu(), generated), dim=1)

    def _graph_capacity(self, input_ids: torch.Tensor, count: int) -> int | None:
        if input_ids.ndim != 2:
            return None
        length = input_ids.shape[-1]
        if (
            not 0 < length <= _MAX_GRAPH_PROMPT
            or not 0 < count <= _MAX_GRAPH_CONTEXT - length
        ):
            return None
        return 512 if length + count <= 512 else _MAX_GRAPH_CONTEXT

    def _generate(
        self, input_ids: torch.Tensor, count: int, eos: int, capacity: int
    ) -> torch.Tensor:
        with self.lock:
            while True:
                try:
                    return self._generate_single(input_ids, count, eos, capacity)
                except torch.OutOfMemoryError:
                    if self._packed_head is None:
                        raise
                if self._packed_projections is not None:
                    self._packed_projections = None
                    _LOGGER.warning(
                        "Retrying translation with dense BF16 QKV, attention output and MLP down weights after a CUDA allocation failed"
                    )
                elif self._packed_gates is not None:
                    self._packed_gates = None
                    _LOGGER.warning(
                        "Retrying translation with dense BF16 gate/up weights after a CUDA allocation failed"
                    )
                else:
                    self._packed_head = None
                    _LOGGER.warning(
                        "Retrying translation with dense BF16 vocabulary weights after a CUDA allocation failed"
                    )
                self.graphs.clear()
                # A failed capture can leave cycles holding the packed buffers.
                gc.collect()

    def _generate_single(
        self, input_ids: torch.Tensor, count: int, eos: int, capacity: int
    ) -> torch.Tensor:
        if capacity not in self.graphs:
            self.graphs[capacity] = _DecodeGraph(
                self.model,
                capacity,
                self.penalty,
                packed_head=self._packed_head,
                packed_gates=self._packed_gates,
                packed_projections=self._packed_projections,
            )
        return self.graphs[capacity].generate(input_ids, count, eos)
