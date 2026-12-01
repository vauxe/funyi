from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def restore_bf16_pair(mantissa, exponent, base):
    mantissa_lanes = (mantissa & 255) | ((mantissa & 0xFF00) << 8)
    exponent_lanes = ((exponent & 15) | ((exponent & 240) << 12)) + base.to(
        tl.uint32
    ) * 0x10001
    return (
        (mantissa_lanes & 0x007F007F)
        | ((mantissa_lanes & 0x00800080) << 8)
        | (exponent_lanes << 7)
    )
