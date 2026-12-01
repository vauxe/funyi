from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "length",
        "write_length",
        "key_head",
        "key_token",
        "value_head",
        "value_token",
    ]
)
def _copy_kv_layer(
    keys,
    values,
    static_keys,
    static_values,
    length,
    write_length,
    key_head,
    key_token,
    value_head,
    value_token,
    KEY_DIM_STRIDE: tl.constexpr,
    VALUE_DIM_STRIDE: tl.constexpr,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(0)
    index = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = index // WIDTH
    dim = index % WIDTH
    live = token < length
    key_offset = head * key_head + token * key_token + dim * KEY_DIM_STRIDE
    value_offset = head * value_head + token * value_token + dim * VALUE_DIM_STRIDE
    key = tl.load(keys + key_offset, live, 0)
    value = tl.load(values + value_offset, live, 0)
    offset = head * CAPACITY * WIDTH + index
    tl.store(static_keys + offset, key, token < write_length)
    tl.store(static_values + offset, value, token < write_length)


def copy_kv_layer(
    keys: torch.Tensor,
    values: torch.Tensor,
    static_keys: torch.Tensor,
    static_values: torch.Tensor,
    length: int,
    *,
    clear_unused: bool = True,
) -> None:
    block = 1024
    _, heads, capacity, width = static_keys.shape
    write_length = capacity if clear_unused else length
    _copy_kv_layer[(heads, triton.cdiv(write_length * width, block))](
        keys,
        values,
        static_keys,
        static_values,
        length,
        write_length,
        keys.stride(1),
        keys.stride(2),
        values.stride(1),
        values.stride(2),
        keys.stride(3),
        values.stride(3),
        capacity,
        width,
        block,
    )
