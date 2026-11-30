from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

_LOGGER = logging.getLogger(__name__)
_VOCAB_TILE_ROWS = 8
_OUTPUT_TILE_ROWS = 8


@triton.jit
def _find_row_bases(weight, bases, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    pairs = tl.arange(0, triton.next_power_of_2(WIDTH // 2))
    valid = pairs < WIDTH // 2
    words = tl.load(weight + row * (WIDTH // 2) + pairs, valid, 0).to(tl.uint32)
    lo = (words >> 7) & 255
    hi = (words >> 23) & 255
    minimum = tl.min(tl.where(valid, tl.minimum(lo, hi), 255), axis=0).to(tl.int32)
    maximum = tl.max(tl.maximum(lo, hi), axis=0).to(tl.int32)
    tl.store(bases + row, tl.where(maximum - minimum < 16, minimum, -1))


@triton.jit
def _pack_rows(weight, row_info, mantissas, exponents, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    info = tl.load(row_info + row)
    mapped = info >> 8
    base = info & 255
    if mapped >= 0:
        pairs = tl.arange(0, triton.next_power_of_2(WIDTH // 2))
        valid = pairs < WIDTH // 2
        words = tl.load(weight + row * (WIDTH // 2) + pairs, valid, 0).to(tl.uint32)
        lo, hi = words & 65535, words >> 16
        lo_mantissa = (lo & 127) | ((lo >> 8) & 128)
        hi_mantissa = (hi & 127) | ((hi >> 8) & 128)
        lo_exponent = ((lo >> 7) & 255) - base
        hi_exponent = ((hi >> 7) & 255) - base
        offsets = mapped * (WIDTH // 2) + pairs
        tl.store(mantissas + offsets, lo_mantissa | (hi_mantissa << 8), valid)
        tl.store(exponents + offsets, lo_exponent | (hi_exponent << 4), valid)


def _pack_separated_rows(matrix, row_info, ranks, count, *, copy_dense):
    try:
        rows = torch.arange(row_info.numel(), device=matrix.device, dtype=torch.int32)
        positions = torch.where(row_info >= 0, ranks - 1, count + rows - ranks)
        ordered = torch.empty_like(row_info)
        ordered.scatter_(0, positions.to(torch.int64), (rows << 8) | (row_info & 255))
        dense = matrix.index_select(0, ordered[count:] >> 8) if copy_dense else None
    except torch.OutOfMemoryError:
        _LOGGER.warning(
            "Using mixed BF16 projection rows after a packing allocation failed"
        )
        return None
    return ordered, dense


def _order_full_rows(bases, column_groups, planes):
    layers, groups = bases.shape
    rows = groups // (planes * column_groups)
    bank = bases.view(layers, planes, rows, column_groups)
    full = (bank >= 0).all(dim=(1, 3))
    ranks = full.cumsum(1, dtype=torch.int32)
    row_ids = torch.arange(rows, device=bases.device, dtype=torch.int32)
    positions = torch.where(full, ranks - 1, ranks[:, -1:] + row_ids - ranks)
    order = torch.empty_like(ranks).scatter_(
        1, positions.to(torch.int64), row_ids.expand_as(ranks)
    )
    columns = torch.arange(column_groups, device=bases.device)
    plane_offsets = torch.arange(planes, device=bases.device) * (rows * column_groups)
    group_order = (
        order[:, :, None, None] * column_groups + plane_offsets[:, None] + columns
    ).view(layers, groups)
    return (
        bases.gather(1, group_order),
        order,
        ranks[:, -1],
        group_order,
        torch.empty_like(bases),
    )


@triton.jit
def _expand(mantissa, exponent, base):
    bits = (
        ((mantissa & 128) << 24) | ((mantissa & 127) << 16) | ((exponent + base) << 23)
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _restore_bf16_pair(mantissa, exponent, base):
    mantissa_lanes = (mantissa & 255) | ((mantissa & 0xFF00) << 8)
    exponent_lanes = ((exponent & 15) | ((exponent & 240) << 12)) + base.to(
        tl.uint32
    ) * 0x10001
    return (
        (mantissa_lanes & 0x007F007F)
        | ((mantissa_lanes & 0x00800080) << 8)
        | (exponent_lanes << 7)
    )


@triton.jit
def _projection_fields(
    weight,
    mantissas,
    exponents,
    info,
    rows,
    offsets,
    group,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_PAIRS: tl.constexpr,
):
    mapped = info >> 8
    base = (info & 255)[:, None]
    compact = mapped[:, None] >= 0
    dense = (rows < ROWS)[:, None] & ~compact
    packed_offsets = mapped[:, None] * GROUP_PAIRS + offsets[None, :]
    pairs = group * GROUP_PAIRS + offsets
    dense_offsets = rows[:, None] * (WIDTH // 2) + pairs[None, :]
    # Each weight tile is used once. The activation is shared across rows.
    mantissa = tl.load(
        mantissas + packed_offsets, compact, 0, eviction_policy="evict_first"
    ).to(tl.uint32)
    exponent = tl.load(
        exponents + packed_offsets, compact, 0, eviction_policy="evict_first"
    ).to(tl.uint32)
    raw = tl.load(weight + dense_offsets, dense, 0, eviction_policy="evict_first").to(
        tl.uint32
    )
    return mantissa, exponent, base, compact, raw


@triton.jit
def _projection_weights(
    weight,
    mantissas,
    exponents,
    info,
    rows,
    offsets,
    group,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_PAIRS: tl.constexpr,
):
    mantissa, exponent, base, compact, raw = _projection_fields(
        weight,
        mantissas,
        exponents,
        info,
        rows,
        offsets,
        group,
        ROWS,
        WIDTH,
        GROUP_PAIRS,
    )
    lo = tl.where(
        compact,
        _expand(mantissa & 255, exponent & 15, base),
        (raw << 16).to(tl.float32, bitcast=True),
    )
    hi = tl.where(
        compact,
        _expand(mantissa >> 8, exponent >> 4, base),
        (raw & 0xFFFF0000).to(tl.float32, bitcast=True),
    )
    return lo, hi


@triton.jit
def _projection_words(
    weight,
    mantissas,
    exponents,
    info,
    rows,
    offsets,
    group,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_PAIRS: tl.constexpr,
):
    mantissa, exponent, base, compact, raw = _projection_fields(
        weight,
        mantissas,
        exponents,
        info,
        rows,
        offsets,
        group,
        ROWS,
        WIDTH,
        GROUP_PAIRS,
    )
    return tl.where(compact, _restore_bf16_pair(mantissa, exponent, base), raw)


@triton.jit
def _accumulate_projection(hidden, pairs, lo, hi, acc_lo, acc_hi):
    activations = tl.load(hidden + pairs).to(tl.uint32)
    act_lo = (activations << 16).to(tl.float32, bitcast=True)
    act_hi = (activations & 0xFFFF0000).to(tl.float32, bitcast=True)
    return acc_lo + lo * act_lo[None, :], acc_hi + hi * act_hi[None, :]


@triton.jit
def _accumulate_words(hidden, pairs, word, acc_lo, acc_hi):
    lo = (word << 16).to(tl.float32, bitcast=True)
    hi = (word & 0xFFFF0000).to(tl.float32, bitcast=True)
    return _accumulate_projection(hidden, pairs, lo, hi, acc_lo, acc_hi)


@triton.jit
def _compact_projection_scores(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    rows,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PIPELINED: tl.constexpr = False,
    COLUMN_GROUPS: tl.constexpr = 1,
):
    if PIPELINED:
        gdc_launch_dependents()
    columns = tl.arange(0, BK)
    group_pairs: tl.constexpr = WIDTH // 2 // COLUMN_GROUPS
    acc_lo = tl.zeros((BN, BK), tl.float32)
    acc_hi = tl.zeros((BN, BK), tl.float32)
    for group in range(COLUMN_GROUPS):
        info = tl.load(row_info + rows * COLUMN_GROUPS + group, rows < ROWS, -1)
        for start in range(0, group_pairs, BK):
            offset = start + columns
            lo, hi = _projection_weights(
                weight,
                mantissas,
                exponents,
                info,
                rows,
                offset,
                group,
                ROWS,
                WIDTH,
                group_pairs,
            )
            if PIPELINED and group == 0 and start == 0:
                gdc_wait()
            acc_lo, acc_hi = _accumulate_projection(
                hidden, group * group_pairs + offset, lo, hi, acc_lo, acc_hi
            )
    return tl.sum(acc_lo + acc_hi, axis=1).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _projection_group_words(
    weight,
    mantissas,
    exponents,
    row_info,
    rows,
    slots,
    valid,
    columns,
    group,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BK: tl.constexpr,
    GROUPS: tl.constexpr,
    FULL: tl.constexpr,
):
    slot = slots * GROUPS + group
    if FULL:
        base = tl.load(row_info + slot) & 255
        offsets = slot[:, None] * BK + columns[None, :]
        m = tl.load(mantissas + offsets, eviction_policy="evict_first").to(tl.uint32)
        e = tl.load(exponents + offsets, eviction_policy="evict_first").to(tl.uint32)
        return _restore_bf16_pair(m, e, base[:, None])
    info = tl.load(row_info + slot, valid, -1)
    return _projection_words(
        weight, mantissas, exponents, info, rows, columns, group, ROWS, WIDTH, BK
    )


@triton.jit
def _accumulate_pair_f32(hidden, pairs, word, accumulator):
    activation = tl.load(hidden + pairs).to(tl.uint32)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 w0, w1, a0, a1;
            .reg .b64 w, a;
            shl.b32 w0, $1, 16;
            and.b32 w1, $1, 0xffff0000;
            shl.b32 a0, $2, 16;
            and.b32 a1, $2, 0xffff0000;
            mov.b64 w, {w0, w1};
            mov.b64 a, {a0, a1};
            fma.rn.f32x2 $0, w, a, $3;
        }
        """,
        "=l,r,r,l",
        [word, activation[None, :], accumulator],
        dtype=tl.uint64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _queued_projection_accumulators(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    rows,
    slots,
    valid,
    columns,
    zero,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BK: tl.constexpr,
    GROUPS: tl.constexpr,
    FULL: tl.constexpr,
):
    first = _projection_group_words(
        weight,
        mantissas,
        exponents,
        row_info,
        rows,
        slots,
        valid,
        columns,
        0,
        ROWS,
        WIDTH,
        BK,
        GROUPS,
        FULL,
    )
    gdc_wait()
    accumulator = _accumulate_pair_f32(hidden, columns, first, zero)
    pending = _projection_group_words(
        weight,
        mantissas,
        exponents,
        row_info,
        rows,
        slots,
        valid,
        columns,
        1,
        ROWS,
        WIDTH,
        BK,
        GROUPS,
        FULL,
    )
    for group in range(2, GROUPS):
        following = _projection_group_words(
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            slots,
            valid,
            columns,
            group,
            ROWS,
            WIDTH,
            BK,
            GROUPS,
            FULL,
        )
        accumulator = _accumulate_pair_f32(
            hidden, (group - 1) * BK + columns, pending, accumulator
        )
        pending = following
    accumulator = _accumulate_pair_f32(
        hidden, (GROUPS - 1) * BK + columns, pending, accumulator
    )
    even = accumulator.to(tl.uint32).to(tl.float32, bitcast=True)
    odd = (accumulator >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return even + odd


@triton.jit
def _prefetched_projection_scores(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    rows,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUPS: tl.constexpr,
):
    gdc_launch_dependents()
    columns = tl.arange(0, BK)
    zero = tl.zeros((BN, BK), tl.uint64)
    accumulator = _queued_projection_accumulators(
        hidden,
        weight,
        mantissas,
        exponents,
        row_info,
        rows,
        rows,
        rows < ROWS,
        columns,
        zero,
        ROWS,
        WIDTH,
        BK,
        GROUPS,
        False,
    )
    return tl.sum(accumulator, axis=1).to(tl.bfloat16)


@triton.jit
def _compact_head_maxima(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    seen,
    maxima,
    indices,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    PENALTY: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    COLUMN_GROUPS: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = tile * BN + tl.arange(0, BN)
    scores = _compact_projection_scores(
        hidden,
        weight,
        mantissas,
        exponents,
        row_info,
        rows,
        ROWS,
        WIDTH,
        BN,
        BK,
        COLUMN_GROUPS=COLUMN_GROUPS,
    )
    repeated = tl.load(seen + rows, rows < ROWS, 0)
    adjusted = tl.where(scores < 0, scores * PENALTY, scores / PENALTY)
    scores = tl.where(rows < ROWS, tl.where(repeated, adjusted, scores), -float("inf"))
    tl.store(maxima + tile, tl.max(scores, axis=0))
    tl.store(indices + tile, tile * BN + tl.argmax(scores, axis=0, tie_break_left=True))


@triton.jit
def _compact_linear(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    output,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    COLUMN_GROUPS: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    if COLUMN_GROUPS > 1 and WIDTH // (2 * COLUMN_GROUPS) == BK:
        scores = _prefetched_projection_scores(
            hidden,
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            ROWS,
            WIDTH,
            BN,
            BK,
            COLUMN_GROUPS,
        )
    else:
        scores = _compact_projection_scores(
            hidden,
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            ROWS,
            WIDTH,
            BN,
            BK,
            True,
            COLUMN_GROUPS,
        ).to(tl.bfloat16)
    tl.store(output + rows, scores, rows < ROWS)


@gluon.jit(do_not_specialize=["compact_count"])
def _separated_projection(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    output,
    compact_count,
    ROWS: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    COPY_DENSE: gl.constexpr,
):
    registers: gl.constexpr = 8 if COPY_DENSE else 16
    load_layout: gl.constexpr = gl.BlockedLayout(
        [1, registers], [1, 32], [2, 2], [1, 0]
    )
    sum_layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [2, 2], [1, 0])
    gdc_launch_dependents()
    tile = gl.program_id(0)
    compact_tiles = gl.cdiv(compact_count, BN)
    packed = tile < compact_tiles
    start = gl.where(packed, tile, tile - compact_tiles) * BN
    rows = start + gl.arange(0, BN, layout=gl.SliceLayout(1, load_layout))
    columns = gl.arange(0, BK, layout=gl.SliceLayout(0, load_layout))
    offsets = rows[:, None] * BK + columns[None, :]
    if packed:
        valid = rows < compact_count
        info = gl.load(row_info + rows, valid, 0)
        mantissa = gl.load(
            mantissas + offsets, valid[:, None], 0, eviction_policy="evict_first"
        ).to(gl.uint32)
        exponent = gl.load(
            exponents + offsets, valid[:, None], 0, eviction_policy="evict_first"
        ).to(gl.uint32)
        words = _restore_bf16_pair(mantissa, exponent, (info & 255)[:, None])
    else:
        valid = rows < ROWS - compact_count
        info = gl.load(row_info + compact_count + rows, valid, 0)
        if not COPY_DENSE:
            offsets = (info >> 8)[:, None] * BK + columns[None, :]
        words = gl.load(
            weight + offsets, valid[:, None], 0, eviction_policy="evict_first"
        ).to(gl.uint32)
    gdc_wait()
    zero = gl.full((BN, BK), 0, gl.float32, layout=load_layout)
    even, odd = _accumulate_words(hidden, columns, words, zero, zero)
    # Keep the column reduction order of the mixed-row projection.
    scores = gl.sum(gl.convert_layout(even + odd, sum_layout), axis=1)
    original = gl.convert_layout(info >> 8, gl.SliceLayout(1, sum_layout))
    valid = gl.convert_layout(valid, gl.SliceLayout(1, sum_layout))
    gl.store(output + original, scores, valid)


@gluon.jit(do_not_specialize=["full_count"])
def _ordered_down_projection(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    order,
    output,
    full_count,
    ROWS: gl.constexpr,
    WIDTH: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    GROUPS: gl.constexpr,
):
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 2], [1, 0])
    sum_layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [8, 1], [1, 0])
    gdc_launch_dependents()
    block = gl.program_id(0)
    full_blocks = full_count // BN
    mixed_blocks = gl.cdiv(ROWS, BN) - full_blocks
    block = gl.where(block < mixed_blocks, block + full_blocks, block - mixed_blocks)
    slots = block * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, load_layout))
    valid = slots < ROWS
    rows = gl.load(order + slots, valid, 0)
    columns = gl.arange(0, BK, layout=gl.SliceLayout(0, load_layout))
    zero = gl.full((BN, BK), 0, gl.uint64, layout=load_layout)
    if block < full_blocks:
        accumulator = _queued_projection_accumulators(
            hidden,
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            slots,
            valid,
            columns,
            zero,
            ROWS,
            WIDTH,
            BK,
            GROUPS,
            True,
        )
    else:
        accumulator = _queued_projection_accumulators(
            hidden,
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            slots,
            valid,
            columns,
            zero,
            ROWS,
            WIDTH,
            BK,
            GROUPS,
            False,
        )
    # Match the mixed-row down projection's FP32 reduction order.
    scores = gl.sum(gl.convert_layout(accumulator, sum_layout), axis=1)
    rows = gl.convert_layout(rows, gl.SliceLayout(1, sum_layout))
    valid = gl.convert_layout(valid, gl.SliceLayout(1, sum_layout))
    gl.store(output + rows, scores, valid)


@gluon.jit
def _gate_prefetch(
    weight,
    mantissas,
    exponents,
    row_info,
    rows,
    slots,
    valid,
    columns,
    N: gl.constexpr,
    WIDTH: gl.constexpr,
    BK: gl.constexpr,
    GROUPS: gl.constexpr,
    FULL: gl.constexpr,
):
    tiles: gl.constexpr = WIDTH // (2 * BK)
    tiles_per_group: gl.constexpr = tiles // GROUPS
    prefetched = ()
    for tile in gl.static_range(tiles):
        group = tile // tiles_per_group
        slot = slots * GROUPS + group
        offset = columns + (tile % tiles_per_group) * BK
        if FULL:
            info = gl.load(row_info + slot)
            address = slot[:, None] * (WIDTH // (2 * GROUPS)) + offset[None, :]
            mantissa = gl.load(mantissas + address, eviction_policy="evict_first").to(
                gl.uint32
            )
            exponent = gl.load(exponents + address, eviction_policy="evict_first").to(
                gl.uint32
            )
            word = _restore_bf16_pair(mantissa, exponent, (info & 255)[:, None])
        else:
            info = gl.load(row_info + slot, valid, -1)
            word = _projection_words(
                weight,
                mantissas,
                exponents,
                info,
                rows,
                offset,
                group,
                2 * N,
                WIDTH,
                WIDTH // (2 * GROUPS),
            )
        prefetched += (word,)
    return prefetched


@gluon.jit(do_not_specialize=["full_count"])
def _compact_gate_up(
    hidden,
    weight,
    mantissas,
    exponents,
    row_info,
    pair_order,
    output,
    full_count,
    N: gl.constexpr,
    WIDTH: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    COLUMN_GROUPS: gl.constexpr,
):
    load_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [2, 2], [1, 0])
    sum_layout: gl.constexpr = gl.BlockedLayout([1, 16], [2, 16], [4, 1], [1, 0])
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 2], [32, 1], [4, 1], [1, 0])
    tiles: gl.constexpr = WIDTH // 2 // BK
    gl.static_assert(WIDTH // 2 == BK * tiles)
    gl.static_assert(tiles % COLUMN_GROUPS == 0)
    gdc_launch_dependents()
    block = gl.program_id(0)
    if pair_order is not None:
        fast_blocks = full_count // BN
        # Give mixed tiles the lowest block IDs to shorten the tail.
        block = (block + fast_blocks) % gl.cdiv(N, BN)
    start = block * BN
    lanes = gl.arange(0, BN * 2, layout=gl.SliceLayout(1, load_layout))
    pairs = start + lanes // 2
    columns = gl.arange(0, BK, layout=gl.SliceLayout(0, load_layout))
    if pair_order is None:
        rows = pairs + (lanes % 2) * N
        prefetched = _gate_prefetch(
            weight,
            mantissas,
            exponents,
            row_info,
            rows,
            rows,
            rows < 2 * N,
            columns,
            N,
            WIDTH,
            BK,
            COLUMN_GROUPS,
            False,
        )
    else:
        rows = gl.load(pair_order + pairs, pairs < N, 0) + (lanes % 2) * N
        slots = start * 2 + lanes
        if block < fast_blocks:
            prefetched = _gate_prefetch(
                weight,
                mantissas,
                exponents,
                row_info,
                rows,
                slots,
                pairs < N,
                columns,
                N,
                WIDTH,
                BK,
                COLUMN_GROUPS,
                True,
            )
        else:
            prefetched = _gate_prefetch(
                weight,
                mantissas,
                exponents,
                row_info,
                rows,
                slots,
                pairs < N,
                columns,
                N,
                WIDTH,
                BK,
                COLUMN_GROUPS,
                False,
            )
    gdc_wait()
    acc_lo = gl.full((2 * BN, BK), 0, gl.float32, layout=load_layout)
    acc_hi = gl.full((2 * BN, BK), 0, gl.float32, layout=load_layout)
    for tile in gl.static_range(tiles):
        acc_lo, acc_hi = _accumulate_words(
            hidden, columns + tile * BK, prefetched[tile], acc_lo, acc_hi
        )
    # Preserve the original FP32 addition order before rounding.
    accumulator = gl.convert_layout(acc_lo + acc_hi, sum_layout)
    projected = gl.sum(accumulator, axis=1).to(gl.bfloat16).to(gl.float32)
    paired = gl.convert_layout(gl.reshape(projected, (BN, 2)), pair_layout)
    gate, up = gl.split(paired)
    activated = (gate / (1.0 + gl.exp(-gate))).to(gl.bfloat16).to(gl.float32)
    columns = start + gl.arange(0, BN, layout=gl.SliceLayout(1, pair_layout))
    original = (
        columns if pair_order is None else gl.load(pair_order + columns, columns < N, 0)
    )
    gl.store(output + original, activated * up, columns < N)


@dataclass(frozen=True)
class PackedBF16Rows:
    mantissas: torch.Tensor
    exponents: torch.Tensor
    row_info: torch.Tensor
    column_groups: int
    dense_rows: torch.Tensor | None = None
    row_order: torch.Tensor | None = None
    full_rows: int = 0
    rows_separated: bool = False

    @classmethod
    def try_pack_many(
        cls,
        weights: tuple[torch.Tensor, ...],
        *,
        column_groups: int = 1,
        separate_dense_rows: bool = False,
        order_full_rows: bool = False,
    ) -> tuple[PackedBF16Rows | None, ...]:
        planes = (
            {(4, 12288, 2048): 2, (6, 2048, 6144): 1}.get(
                (column_groups, *weights[0].shape), 0
            )
            if order_full_rows
            else 0
        )
        if column_groups != 1:
            weights = tuple(
                weight.view(-1, weight.shape[1] // column_groups) for weight in weights
            )
        size, width = weights[0].shape
        separate_dense_rows = (
            separate_dense_rows
            and column_groups == 1
            and width == 2048
            and size in (2048, 3072)
        )
        try:
            words = tuple(weight.view(torch.int32) for weight in weights)
            bases = weights[0].new_empty((len(weights), size), dtype=torch.int32)
            for matrix, base in zip(words, bases.unbind()):
                _find_row_bases[(size,)](matrix, base, width)
            row_order = group_order = None
            if planes:
                try:
                    bases, row_order, full_counts, group_order, packing_info = (
                        _order_full_rows(bases, column_groups, planes)
                    )
                except torch.OutOfMemoryError:
                    _LOGGER.warning(
                        "Using mixed BF16 rows after a packing allocation failed"
                    )
            good = bases >= 0
            ranks = good.cumsum(1, dtype=torch.int32)
            # The low byte stores the exponent base. A dense row keeps its -1 sentinel.
            row_infos = ((ranks - 1) << 8) | bases
            if group_order is None:
                packing_info = row_infos
                counts = ranks[:, -1].tolist()
            else:
                packing_info.scatter_(1, group_order, row_infos)
                counts, full_counts = torch.stack((ranks[:, -1], full_counts)).tolist()
                del group_order
            packed = []
            for i, (matrix, row_info, rank, count) in enumerate(
                zip(words, row_infos.unbind(), ranks.unbind(), counts, strict=True)
            ):
                if count * 2 < size:
                    packed.append(None)
                    continue
                mantissas = matrix.new_empty((count, width // 2), dtype=torch.uint16)
                exponents = matrix.new_empty((count, width // 2), dtype=torch.uint8)
                _pack_rows[(size,)](
                    matrix, packing_info[i], mantissas, exponents, width
                )
                dense_rows = None
                separated = None
                if separate_dense_rows:
                    separated = _pack_separated_rows(
                        matrix, row_info, rank, count, copy_dense=size == 2048
                    )
                if separated is not None:
                    row_info, dense_rows = separated
                packed.append(
                    cls(
                        mantissas,
                        exponents,
                        row_info,
                        column_groups,
                        dense_rows,
                        row_order[i] if row_order is not None else None,
                        full_counts[i] if row_order is not None else 0,
                        separated is not None,
                    )
                )
        except torch.OutOfMemoryError:
            _LOGGER.warning(
                "Using dense BF16 translation weights after a packing allocation failed"
            )
            return (None,) * len(weights)
        return tuple(packed)

    def candidates(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        seen: torch.Tensor,
        penalty: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size, width = weight.shape
        tiles = triton.cdiv(size, _VOCAB_TILE_ROWS)
        maxima = hidden.new_empty(tiles, dtype=torch.float32)
        indices = hidden.new_empty(tiles, dtype=torch.int64)
        _compact_head_maxima[(tiles,)](
            hidden.view(torch.int32),
            weight.view(torch.int32),
            self.mantissas,
            self.exponents,
            self.row_info,
            seen,
            maxima,
            indices,
            size,
            width,
            penalty,
            _VOCAB_TILE_ROWS,
            256,
            self.column_groups,
            num_stages=1,
            maxnreg=96 if width == 2048 else None,
        )
        return maxima, indices

    def gate_up(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        size, width = weight.shape
        size //= 2
        activated = hidden.new_empty((*hidden.shape[:-1], size))
        _compact_gate_up[(triton.cdiv(size, 4),)](
            hidden.view(torch.int32),
            weight.view(torch.int32),
            self.mantissas,
            self.exponents,
            self.row_info,
            self.row_order,
            activated,
            self.full_rows,
            size,
            width,
            4,
            256,
            self.column_groups,
            launch_pdl=True,
            num_stages=1,
            num_warps=4,
            maxnreg=96 if self.row_order is not None else None,
        )
        return activated

    def project(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        size, width = weight.shape
        output = hidden.new_empty((*hidden.shape[:-1], size))
        if self.rows_separated:
            copy_dense = self.dense_rows is not None
            block_n = _OUTPUT_TILE_ROWS if copy_dense else 4
            count = self.mantissas.shape[0]
            tiles = triton.cdiv(count, block_n) + triton.cdiv(size - count, block_n)
            _separated_projection[(tiles,)](
                hidden.view(torch.int32),
                self.dense_rows if copy_dense else weight.view(torch.int32),
                self.mantissas,
                self.exponents,
                self.row_info,
                output,
                count,
                size,
                block_n,
                width // 2,
                copy_dense,
                launch_pdl=True,
                num_stages=1,
                num_warps=4,
                maxnreg=88,
            )
            return output
        if self.row_order is not None and width == 6144:
            _ordered_down_projection[(triton.cdiv(size, 8),)](
                hidden.view(torch.int32),
                weight.view(torch.int32),
                self.mantissas,
                self.exponents,
                self.row_info,
                self.row_order,
                output,
                self.full_rows,
                size,
                width,
                8,
                512,
                self.column_groups,
                launch_pdl=True,
                num_stages=1,
                num_warps=8,
            )
            return output
        if width == 6144:
            block_n, block_k, warps = 8, 512, 8
        elif size == 2048:
            block_n, block_k, warps = 8, 1024, 8
        else:
            block_n, block_k, warps = 4, 1024, 4
        _compact_linear[(triton.cdiv(size, block_n),)](
            hidden.view(torch.int32),
            weight.view(torch.int32),
            self.mantissas,
            self.exponents,
            self.row_info,
            output,
            size,
            width,
            block_n,
            block_k,
            self.column_groups,
            launch_pdl=True,
            num_stages=1,
            num_warps=warps,
            maxnreg=88 if width == 2048 else None,
        )
        return output
