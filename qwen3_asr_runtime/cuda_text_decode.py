from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from transformers.activations import SiLUActivation
from triton.language.extra.cuda import libdevice

from .fused_rmsnorm import fused_rmsnorm_forward
from .hf_qwen3_asr.modeling_qwen3_asr import Qwen3ASRThinkerForConditionalGeneration

if TYPE_CHECKING:
    from transformers.cache_utils import StaticCache

    from .decode_runtime import DecodeBuffers


@triton.jit
def _decode_rotary(
    inv_freq, position_ids, cos, sin, SCALE: tl.constexpr, HALF: tl.constexpr
):
    offsets = tl.arange(0, HALF)
    position = tl.load(position_ids).to(tl.float32)
    angle = tl.load(inv_freq + offsets).to(tl.float32) * position
    cosine = libdevice.cos(angle) * SCALE
    sine = libdevice.sin(angle) * SCALE
    tl.store(cos + offsets, cosine)
    tl.store(cos + offsets + HALF, cosine)
    tl.store(sin + offsets, sine)
    tl.store(sin + offsets + HALF, sine)


@triton.jit
def _decode_swiglu(gate_up, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(gate_up + offsets, offsets < WIDTH, 0).to(tl.float32)
    up = tl.load(gate_up + WIDTH + offsets, offsets < WIDTH, 0).to(tl.float32)
    # Triton's div_rn flushes subnormal values that Torch preserves.
    activated = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=(gate, 1.0 + libdevice.exp(-gate)),
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    activated = activated.to(tl.bfloat16).to(tl.float32)
    tl.store(gate_up + offsets, activated * up, offsets < WIDTH)


@triton.jit
def _advance_decode_position(cache_position, position_ids):
    tl.store(cache_position, tl.load(cache_position) + 1)
    offsets = tl.arange(0, 4)
    positions = tl.load(position_ids + offsets, offsets < 3, 0)
    tl.store(position_ids + offsets, positions + 1, offsets < 3)


@triton.jit
def _load_residual(x, residual, offset):
    value = tl.load(x + offset).to(tl.float32)
    if residual is not None:
        value = (
            (value + tl.load(residual + offset).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    return value


@triton.jit
def _inverse_rms(x, residual, EPS: tl.constexpr, WIDTH: tl.constexpr):
    # Match the four adjacent elements and warp reductions used by torch RMSNorm.
    LANES: tl.constexpr = 32 if WIDTH == 128 else 128
    offsets = tl.arange(0, LANES) * 4
    squares = tl.zeros((LANES,), tl.float32)
    for block in tl.static_range(WIDTH // (LANES * 4)):
        for component in tl.static_range(4):
            value = _load_residual(x, residual, offsets + block * LANES * 4 + component)
            squares = tl.fma(value, value, squares)
    if WIDTH == 128:
        total = tl.sum(squares, axis=0)
    else:
        total = tl.sum(tl.sum(tl.reshape(squares, (4, 32)), axis=1), axis=0)
    return tl.rsqrt(total * (1.0 / WIDTH) + EPS)


@triton.jit
def _residual_rms(
    x, residual, weight, normalized, combined, EPS: tl.constexpr, WIDTH: tl.constexpr
):
    inverse = _inverse_rms(x, residual, EPS, WIDTH)
    offsets = tl.arange(0, WIDTH)
    value = _load_residual(x, residual, offsets)
    if combined is not None:
        tl.store(combined + offsets, value)
    scale = tl.load(weight + offsets).to(tl.float32)
    tl.store(normalized + offsets, scale * (inverse * value))


def residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm: torch.nn.Module,
    *,
    keep_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    normalized = torch.empty_like(x)
    combined = torch.empty_like(x) if keep_residual else None
    _residual_rms[(1,)](
        x,
        residual,
        norm.weight,
        normalized,
        combined,
        norm.variance_epsilon,
        x.shape[-1],
        num_warps=4,
        enable_fp_fusion=False,
    )
    return normalized, combined


@triton.jit
def _prepare_qkv(
    qkv,
    q_weight,
    k_weight,
    cos,
    sin,
    queries,
    keys,
    values,
    position,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    head = tl.program_id(0)
    source = qkv + head * WIDTH
    if head < QUERY_HEADS:
        inverse = _inverse_rms(source, None, Q_EPS, WIDTH)
        weight = q_weight
    else:
        inverse = _inverse_rms(source, None, K_EPS, WIDTH)
        weight = k_weight

    dims = tl.arange(0, WIDTH)
    other = (dims + WIDTH // 2) % WIDTH
    value = tl.load(source + dims).to(tl.float32)
    rotated = tl.load(source + other).to(tl.float32)
    scale = tl.load(weight + dims).to(tl.float32)
    rotated_scale = tl.load(weight + other).to(tl.float32)
    value = (scale * (inverse * value)).to(tl.bfloat16).to(tl.float32)
    rotated = (rotated_scale * (inverse * rotated)).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(dims < WIDTH // 2, -rotated, rotated)
    cosine = tl.load(cos + dims).to(tl.float32)
    sine = tl.load(sin + dims).to(tl.float32)
    left = (value * cosine).to(tl.bfloat16).to(tl.float32)
    right = (rotated * sine).to(tl.bfloat16).to(tl.float32)
    result = left + right

    if head < QUERY_HEADS:
        tl.store(queries + head * WIDTH + dims, result)
    else:
        offset = ((head - QUERY_HEADS) * CAPACITY + tl.load(position)) * WIDTH
        tl.store(keys + offset + dims, result)
        tl.store(values + offset + dims, tl.load(source + KV_HEADS * WIDTH + dims))


@triton.jit
def _rotate_prefill(
    q,
    k,
    cos,
    sin,
    out_q,
    out_k,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    token = row // (QUERY_HEADS + KV_HEADS)
    head = row % (QUERY_HEADS + KV_HEADS)
    is_query = head < QUERY_HEADS
    query_offset = (token * QUERY_HEADS + head) * WIDTH
    key_offset = (token * KV_HEADS + head - QUERY_HEADS) * WIDTH
    source = tl.where(is_query, q + query_offset, k + key_offset)
    dims = tl.arange(0, WIDTH)
    half = WIDTH // 2
    rotated_dims = (dims + half) % WIDTH
    value = tl.load(source[:, None] + dims[None, :]).to(tl.float32)
    rotated = tl.load(source[:, None] + rotated_dims[None, :]).to(tl.float32)
    rotated = tl.where(dims[None, :] < half, -rotated, rotated)
    position = token[:, None] * WIDTH + dims[None, :]
    cosine = tl.load(cos + position).to(tl.float32)
    sine = tl.load(sin + position).to(tl.float32)
    left = (value * cosine).to(tl.bfloat16).to(tl.float32)
    right = (rotated * sine).to(tl.bfloat16).to(tl.float32)
    result = left + right
    tl.store(out_q + query_offset[:, None] + dims[None, :], result, is_query[:, None])
    tl.store(out_k + key_offset[:, None] + dims[None, :], result, ~is_query[:, None])


def rotate_prefill_queries_and_keys(
    queries: torch.Tensor, keys: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, tokens, query_heads, width = queries.shape
    kv_heads = keys.shape[2]
    q = torch.empty_like(queries)
    k = torch.empty_like(keys)
    block_rows = 4
    _rotate_prefill[(batch * tokens * (query_heads + kv_heads) // block_rows,)](
        queries,
        keys,
        cos,
        sin,
        q,
        k,
        query_heads,
        kv_heads,
        width,
        block_rows,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q.transpose(1, 2), k.transpose(1, 2)


@triton.jit
def _attention_partials(
    query,
    keys,
    values,
    position,
    prompt_mask,
    numerator,
    maximum,
    denominator,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    last = tl.load(position)
    if tile * BLOCK <= last:
        rows = tile * BLOCK + tl.arange(0, BLOCK)
        dims = tl.arange(0, WIDTH)
        visible = tl.load(prompt_mask + rows, rows <= last, 0) != 0
        offsets = ((head // GROUPS) * CAPACITY + rows[:, None]) * WIDTH + dims[None, :]
        q = tl.load(query + head * WIDTH + dims).to(tl.float32)
        k = tl.load(keys + offsets, visible[:, None], 0).to(tl.float32)
        v = tl.load(values + offsets, visible[:, None], 0).to(tl.float32)
        scores = tl.where(
            visible, tl.sum(k * q[None, :], axis=1) * SCALE, -float("inf")
        )
        highest = tl.max(scores, axis=0)
        shift = tl.where(highest == -float("inf"), 0.0, highest)
        weights = tl.exp(scores - shift)
        partial = head * TILES + tile
        tl.store(
            numerator + partial * WIDTH + dims, tl.sum(v * weights[:, None], axis=0)
        )
        tl.store(maximum + partial, highest)
        tl.store(denominator + partial, tl.sum(weights, axis=0))


@triton.jit
def _attention_merge(
    position,
    numerator,
    maximum,
    denominator,
    output,
    WIDTH: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_AXIS: tl.constexpr,
    DIM_AXIS: tl.constexpr,
):
    head = tl.program_id(0)
    dims = tl.program_id(1) * DIM_AXIS + tl.arange(0, DIM_AXIS)
    tiles = tl.arange(0, TILE_AXIS)
    visible = tiles <= tl.load(position) // BLOCK
    partial = head * TILES + tiles
    peaks = tl.load(maximum + partial, visible, -float("inf"))
    highest = tl.max(peaks, axis=0)
    shift = tl.where(highest == -float("inf"), 0.0, highest)
    scales = tl.exp(peaks - shift)
    weights = tl.load(denominator + partial, visible, 0)
    sums = tl.load(
        numerator + partial[:, None] * WIDTH + dims[None, :], visible[:, None], 0
    )
    total = tl.sum(weights * scales, axis=0)
    result = tl.sum(sums * scales[:, None], axis=0) / tl.where(total > 0, total, 1.0)
    tl.store(output + head * WIDTH + dims, result)


class _DecodeAttention:
    """Reuse split-KV scratch within a decode step, across its layers."""

    def __init__(
        self, like: torch.Tensor, capacity: int, heads: int, width: int
    ) -> None:
        self.block = 64
        self.tiles = triton.cdiv(capacity, self.block)
        self.tile_axis = triton.next_power_of_2(self.tiles)
        self.dim_axis = min(width, max(8, 2048 // self.tile_axis))
        self.numerator = like.new_empty((heads, self.tiles, width), dtype=torch.float32)
        self.maximum = like.new_empty((heads, self.tiles), dtype=torch.float32)
        self.denominator = torch.empty_like(self.maximum)
        self.output = like.new_empty((heads, width))

    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        position: torch.Tensor,
        prompt_mask: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        heads, width = query.shape
        kv_heads, capacity, _ = keys.shape
        scratch = self.numerator, self.maximum, self.denominator
        _attention_partials[(heads, self.tiles)](
            query,
            keys,
            values,
            position,
            prompt_mask,
            *scratch,
            capacity,
            width,
            heads // kv_heads,
            self.tiles,
            self.block,
            scale,
        )
        _attention_merge[(heads, width // self.dim_axis)](
            position,
            *scratch,
            self.output,
            width,
            self.tiles,
            self.block,
            self.tile_axis,
            self.dim_axis,
        )
        return self.output


class FusedCudaTextDecoder:
    def __init__(self, thinker: Qwen3ASRThinkerForConditionalGeneration):
        self.thinker = thinker
        config = thinker.config.text_config
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

    def advance(self, buffers: DecodeBuffers) -> None:
        _advance_decode_position[(1,)](
            buffers.cache_position, buffers.position_ids, num_warps=1
        )

    @classmethod
    def for_model(cls, thinker: torch.nn.Module) -> FusedCudaTextDecoder | None:
        if type(thinker) is not Qwen3ASRThinkerForConditionalGeneration:
            return None
        text = thinker.model
        config = text.config
        if (
            config._attn_implementation != "flashinfer"
            or config.hidden_size != 2048
            or config.head_dim != 128
            or config.num_hidden_layers == 0
            or text.rotary_emb.rope_type != "default"
            or thinker.lm_head.out_features != config.vocab_size
        ):
            return None
        norms = [text.norm]
        for layer in text.layers:
            if not hasattr(layer.self_attn, "qkv_proj"):
                return None
            norms.extend(
                (
                    layer.input_layernorm,
                    layer.post_attention_layernorm,
                    layer.self_attn.q_norm,
                    layer.self_attn.k_norm,
                )
            )
        if any(
            getattr(norm.forward, "__func__", None) is not fused_rmsnorm_forward
            or norm.weight.dtype != torch.bfloat16
            for norm in norms
        ):
            return None
        return cls(thinker)

    def __call__(self, buffers: DecodeBuffers, cache: StaticCache) -> torch.Tensor:
        text = self.thinker.model
        residual = text.embed_tokens(buffers.input_ids)
        attention = _DecodeAttention(
            residual, cache.max_cache_len, self.query_heads, self.head_dim
        )
        cos = residual.new_empty(self.head_dim)
        sin = torch.empty_like(cos)
        _decode_rotary[(1,)](
            text.rotary_emb.inv_freq,
            buffers.position_ids,
            cos,
            sin,
            text.rotary_emb.attention_scaling,
            self.head_dim // 2,
            num_warps=1,
        )
        update = None
        for layer, cached in zip(text.layers, cache.layers, strict=True):
            if update is None:
                hidden = layer.input_layernorm(residual)
            else:
                hidden, residual = residual_rms_norm(
                    update, residual, layer.input_layernorm
                )
            self_attn = layer.self_attn
            qkv = self_attn.qkv_proj(hidden)
            query = qkv.new_empty((self.query_heads, self.head_dim))
            _prepare_qkv[(self.query_heads + self.kv_heads,)](
                qkv,
                self_attn.q_norm.weight,
                self_attn.k_norm.weight,
                cos,
                sin,
                query,
                cached.keys,
                cached.values,
                buffers.cache_position,
                self_attn.q_norm.variance_epsilon,
                self_attn.k_norm.variance_epsilon,
                self.query_heads,
                self.kv_heads,
                self.head_dim,
                cached.keys.shape[2],
                num_warps=1,
                enable_fp_fusion=False,
            )
            attended = attention(
                query,
                cached.keys[0],
                cached.values[0],
                buffers.cache_position,
                buffers.attention_mask,
                self_attn.scaling,
            )
            update = self_attn.o_proj(attended.view(1, 1, -1))
            hidden, residual = residual_rms_norm(
                update, residual, layer.post_attention_layernorm
            )
            mlp = layer.mlp
            if (
                type(getattr(mlp, "gate_up_proj", None)) is torch.nn.Linear
                and type(mlp.act_fn) is SiLUActivation
            ):
                gate_up = mlp.gate_up_proj(hidden)
                _decode_swiglu[(triton.cdiv(mlp.intermediate_size, 256),)](
                    gate_up,
                    mlp.intermediate_size,
                    256,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                update = mlp.down_proj(gate_up[..., : mlp.intermediate_size])
            else:
                update = mlp(hidden)
        hidden, _ = residual_rms_norm(update, residual, text.norm, keep_residual=False)
        return self.thinker.lm_head(hidden)
