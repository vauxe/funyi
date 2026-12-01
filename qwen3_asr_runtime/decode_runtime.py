# coding=utf-8
"""
Custom decode loop with CUDA graph capture for Qwen3-ASR thinker.

Replaces transformers `generate` for ASR decoding. Prefill still runs through
the normal HF forward (variable length, once per transcribe). Decode steps run
against fixed-shape buffers and a StaticCache, and a single decode step is
captured into a CUDA graph that is replayed for subsequent tokens.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, List, Sequence

import torch
from transformers.cache_utils import DynamicCache, StaticCache

from .cuda_serialization import CUDA_GRAPH_CAPTURE_LOCK, cuda_graph_warmup_stream


@dataclass
class DecodeBuffers:
    input_ids: torch.Tensor  # [B, 1]
    attention_mask: torch.Tensor  # [B, max_len]
    cache_position: torch.Tensor  # [1]
    position_ids: torch.Tensor  # [3, B, 1] multimodal rope positions


def _normalize_eos_ids(eos: Any) -> List[int]:
    if eos is None:
        return []
    if isinstance(eos, (list, tuple, set)):
        return [int(x) for x in eos]
    return [int(eos)]


# Qwen3-ASR uses these as the default EOS token ids when the model's
# generation_config is missing.
_UPSTREAM_DEFAULT_EOS_TOKEN_IDS = [151645, 151643]
ProfileCallback = Callable[[str, float], None]


def _resolve_eos_token_ids(thinker: Any, explicit: Any = None) -> List[int]:
    if explicit is not None:
        return _normalize_eos_ids(explicit)
    gen_cfg = getattr(thinker, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        return _normalize_eos_ids(gen_cfg.eos_token_id)
    cfg_eos = getattr(thinker.config, "eos_token_id", None)
    if cfg_eos is not None:
        return _normalize_eos_ids(cfg_eos)
    return list(_UPSTREAM_DEFAULT_EOS_TOKEN_IDS)


class _ProfileSection:
    def __init__(self, owner: Any, name: str) -> None:
        self.owner = owner
        self.name = name
        self.start: float | None = None

    def __enter__(self) -> None:
        self.start = self.owner._profile_start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.owner._profile_stop(self.name, self.start)
        return False


class CudaGraphCaptureRequired(RuntimeError):
    """Raised when a frozen CUDA graph decoder would need a larger capture."""


class _StaticPrefillCache(DynamicCache):
    """Write the warmed decode cache while prefill attends to the original K/V."""

    def __init__(self, cache: StaticCache, copy_layer: Callable) -> None:
        super().__init__()
        self.cache = cache
        self.copy_layer = copy_layer

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = self.cache.layers[layer_idx]
        self.copy_layer(
            key_states,
            value_states,
            layer.keys,
            layer.values,
            key_states.size(2),
            clear_unused=False,
        )
        return key_states, value_states


class CudaGraphDecoder:
    """
    Reusable decode runtime. One instance per thinker; it re-allocates buffers
    on the first call that needs more room and keeps the CUDA graph across
    subsequent calls as long as max_len does not grow past the captured value.
    """

    def __init__(self, thinker: Any, *, graph_len_bucket: int = 1) -> None:
        self.thinker = thinker
        self.device = next(thinker.parameters()).device
        self.dtype = next(thinker.parameters()).dtype
        self.graph_len_bucket = max(1, int(graph_len_bucket))
        text_config = thinker.config.text_config
        self.text_config = text_config
        self.num_layers = int(text_config.num_hidden_layers)
        self.num_kv_heads = int(text_config.num_key_value_heads)
        self.head_dim = int(text_config.head_dim)

        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_max_len: int = 0
        self._buffers: DecodeBuffers | None = None
        self._static_cache: StaticCache | None = None
        self._profile_callback: ProfileCallback | None = None
        self._runtime_capture_enabled = True
        self._copy_kv_layer = None
        self._fused_decode = None
        if (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device) == (12, 0)
            and all(
                parameter.device == self.device for parameter in thinker.parameters()
            )
        ):
            from .quant_linears import triton

            if triton is not None:
                from .cuda_kv_cache import copy_kv_layer

                self._copy_kv_layer = copy_kv_layer
                if self.dtype == torch.bfloat16:
                    from .cuda_text_decode import FusedCudaTextDecoder

                    self._fused_decode = FusedCudaTextDecoder.for_model(thinker)

    def set_profile_callback(self, callback: ProfileCallback | None) -> None:
        """Install an optional timing callback used only by profiling tools."""
        self._profile_callback = callback

    def reset_graph(self) -> None:
        graph = self._graph
        if graph is not None:
            graph.reset()
        self._graph = None
        self._graph_max_len = 0

    def reset_runtime(self) -> None:
        if not self._runtime_capture_enabled and self._graph is not None:
            return
        self.reset_graph()
        self._buffers = None
        self._static_cache = None

    def freeze_runtime_capture(self) -> None:
        if self._graph is None:
            raise RuntimeError(
                "cannot freeze CUDA graph capture before a graph is captured"
            )
        self._runtime_capture_enabled = False

    @property
    def runtime_capture_enabled(self) -> bool:
        return self._runtime_capture_enabled

    @torch.inference_mode()
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        input_features: torch.Tensor | None,
        attention_mask: torch.Tensor,
        feature_attention_mask: torch.Tensor | None,
        max_new_tokens: int,
        eos_token_id: Any = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("CudaGraphDecoder currently supports batch size 1.")
        if not self.device.type == "cuda":
            raise RuntimeError("CudaGraphDecoder requires a CUDA device.")

        eos_set = set(_resolve_eos_token_ids(self.thinker, eos_token_id))

        prompt_len = int(input_ids.shape[1])
        max_len = prompt_len + int(max_new_tokens)
        prefill_cache = self._make_prefill_cache(max_len)

        # Reset rope_deltas so prefill recomputes it.
        self.thinker.rope_deltas = None

        # --- Prefill (variable-length forward through the HF path) ---
        cache_position = torch.arange(prompt_len, device=self.device)

        prefill_out = self.thinker(
            input_ids=input_ids,
            input_features=input_features,
            attention_mask=attention_mask,
            feature_attention_mask=feature_attention_mask,
            past_key_values=prefill_cache,
            cache_position=cache_position,
            logits_to_keep=1,
            use_cache=True,
            return_dict=True,
        )
        next_token = prefill_out.logits[:, -1, :].argmax(dim=-1)
        del prefill_out
        next_token_id = int(next_token.item())
        generated: List[int] = []
        if next_token_id in eos_set:
            return self._build_output(input_ids, generated)
        generated.append(next_token_id)
        if len(generated) >= max_new_tokens:
            return self._build_output(input_ids, generated)

        rope_deltas = self.thinker.rope_deltas
        if rope_deltas is None:
            raise RuntimeError(
                "thinker.rope_deltas missing after prefill; cannot run decode loop."
            )

        static_cache, buffers = self._finish_prefill(prefill_cache, max_len, prompt_len)
        del prefill_cache
        return self._decode_after_prefill(
            input_ids=input_ids,
            prompt_attention_mask=attention_mask,
            prefix_len=prompt_len,
            next_input_id=next_token_id,
            generated=generated,
            static_cache=static_cache,
            buffers=buffers,
            rope_deltas=rope_deltas,
            eos_set=eos_set,
            max_new_tokens=max_new_tokens,
        )

    @torch.inference_mode()
    def generate_with_draft(
        self,
        *,
        input_ids: torch.Tensor,
        input_features: torch.Tensor | None,
        attention_mask: torch.Tensor,
        feature_attention_mask: torch.Tensor | None,
        draft_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: Any = None,
        stats: dict[str, int] | None = None,
    ) -> torch.Tensor:
        """Graph-aware counterpart of ``generate()`` with speculative draft.

        Verifier prefill runs once over ``prompt + draft``. The verified prefix
        is carried into the tail decode loop against the static CUDA graph cache.
        See ``spec_decode.py`` for the non-graph variant and the BF16 caveat.
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("CudaGraphDecoder currently supports batch size 1.")
        if self.device.type != "cuda":
            raise RuntimeError("CudaGraphDecoder requires a CUDA device.")
        prompt_len = int(input_ids.shape[1])
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return self._build_output(input_ids, [])

        draft = [int(x) for x in draft_ids][:max_new_tokens]
        if not draft:
            raise ValueError(
                "generate_with_draft requires a non-empty draft; use generate() instead."
            )

        eos_set = set(_resolve_eos_token_ids(self.thinker, eos_token_id))

        K = len(draft)
        max_len = prompt_len + max_new_tokens
        prefill_cache = self._make_prefill_cache(max_len)

        self.thinker.rope_deltas = None

        draft_t = torch.tensor([draft], dtype=input_ids.dtype, device=self.device)
        ext_input_ids = torch.cat([input_ids, draft_t], dim=1)
        ext_attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, K), dtype=attention_mask.dtype, device=self.device),
            ],
            dim=1,
        )
        ext_len = prompt_len + K

        cache_position = torch.arange(ext_len, device=self.device)
        prefill_out = self.thinker(
            input_ids=ext_input_ids,
            input_features=input_features,
            attention_mask=ext_attention_mask,
            feature_attention_mask=feature_attention_mask,
            past_key_values=prefill_cache,
            cache_position=cache_position,
            logits_to_keep=K + 1,
            use_cache=True,
            return_dict=True,
        )
        preds = prefill_out.logits[0].argmax(dim=-1).tolist()
        del prefill_out

        accepted = 0
        for j in range(K):
            if preds[j] == draft[j]:
                accepted += 1
            else:
                break

        if stats is not None:
            stats["draft_tokens"] = K
            stats["accepted_tokens"] = accepted

        generated: List[int] = list(draft[:accepted])
        if len(generated) >= max_new_tokens:
            return self._build_output(input_ids, generated)
        next_id = int(preds[accepted])
        if next_id in eos_set:
            return self._build_output(input_ids, generated)
        generated.append(next_id)
        if len(generated) >= max_new_tokens:
            return self._build_output(input_ids, generated)

        rope_deltas = self.thinker.rope_deltas
        if rope_deltas is None:
            raise RuntimeError(
                "thinker.rope_deltas missing after prefill; cannot run decode loop."
            )

        effective_len = prompt_len + accepted
        static_cache, buffers = self._finish_prefill(
            prefill_cache, max_len, effective_len
        )
        del prefill_cache

        return self._decode_after_prefill(
            input_ids=input_ids,
            prompt_attention_mask=attention_mask,
            prefix_len=effective_len,
            next_input_id=next_id,
            generated=generated,
            static_cache=static_cache,
            buffers=buffers,
            rope_deltas=rope_deltas,
            eos_set=eos_set,
            max_new_tokens=max_new_tokens,
        )

    def _decode_after_prefill(
        self,
        *,
        input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        prefix_len: int,
        next_input_id: int,
        generated: List[int],
        static_cache: StaticCache,
        buffers: DecodeBuffers,
        rope_deltas: torch.Tensor,
        eos_set: set,
        max_new_tokens: int,
    ) -> torch.Tensor:
        """Run the warmup + graph-capture + decode loop from a prefilled state.

        ``prefix_len`` is the number of positions already in ``static_cache``
        (equal to ``prompt_len`` for the plain path, ``prompt_len + accepted``
        for the spec path). ``next_input_id`` is fed at slot ``prefix_len``.
        ``generated`` must already include ``next_input_id`` as its last entry.
        """
        prompt_len = int(prompt_attention_mask.shape[1])
        graph_len = int(buffers.attention_mask.shape[1])
        uses_mask = self._fused_decode is None or any(static_cache.is_sliding)
        buffers.attention_mask[:, :prompt_len] = prompt_attention_mask
        if uses_mask:
            buffers.attention_mask[:, prompt_len:].zero_()
            if prefix_len > prompt_len:
                buffers.attention_mask[:, prompt_len:prefix_len] = 1
        else:
            # The device position limits visibility. Generated positions are unpadded.
            buffers.attention_mask[:, prompt_len:].fill_(1)

        current_len = prefix_len + 1
        buffers.input_ids[0, 0] = int(next_input_id)
        if uses_mask:
            buffers.attention_mask[0, current_len - 1] = 1
        buffers.cache_position[0] = current_len - 1
        self._update_position_ids(buffers, rope_deltas)

        graph_ready = self._graph is not None and self._graph_max_len == graph_len
        first_step_replayed = (
            graph_ready and self.text_config._attn_implementation == "flashinfer"
        )
        if first_step_replayed:
            self._replay_graph()
        else:
            warmup_logits = self._decode_forward(
                buffers,
                static_cache,
                attention_mask_slice=buffers.attention_mask[:, :current_len],
            )
            torch.argmax(
                warmup_logits[:, -1, :], dim=-1, keepdim=True, out=buffers.input_ids
            )
            del warmup_logits

        first_id = int(buffers.input_ids.item())
        if first_id in eos_set:
            return self._build_output(input_ids, generated)
        generated.append(first_id)
        if len(generated) >= max_new_tokens:
            return self._build_output(input_ids, generated)

        if not first_step_replayed:
            if uses_mask:
                buffers.attention_mask[0, current_len] = 1
            buffers.cache_position[0] = current_len
            self._update_position_ids(buffers, rope_deltas)

        if not graph_ready:
            if self._profile_callback is None:
                self._capture_graph(
                    buffers=buffers,
                    static_cache=static_cache,
                )
            else:
                with self._profile_section("cuda_graph.capture_total"):
                    self._capture_graph(
                        buffers=buffers,
                        static_cache=static_cache,
                    )

        while len(generated) < max_new_tokens:
            self._replay_graph()
            tok_id = int(buffers.input_ids.item())
            if tok_id in eos_set:
                break
            generated.append(tok_id)

        return self._build_output(input_ids, generated)

    # ---------- internals ----------

    def _replay_graph(self) -> None:
        assert self._graph is not None
        if self._profile_callback is None:
            self._graph.replay()
        else:
            with self._profile_section("cuda_graph.replay"):
                self._graph.replay()

    def _make_prefill_cache(self, max_len: int) -> DynamicCache:
        if not self._runtime_capture_enabled:
            _, buffers = self._ensure_decode_state(max_len)
            graph_len = buffers.attention_mask.shape[1]
            if self._graph is None or self._graph_max_len != graph_len:
                raise CudaGraphCaptureRequired(
                    f"frozen CUDA graph is not available for graph_len={graph_len}; "
                    f"captured graph_len={self._graph_max_len}"
                )

        cache = self._static_cache
        if (
            self._fused_decode is not None
            and self._graph is not None
            and cache is not None
            and cache.max_cache_len >= max_len
            and not any(cache.is_sliding)
        ):
            return _StaticPrefillCache(cache, self._copy_kv_layer)
        return DynamicCache()

    def _finish_prefill(
        self, prefill: DynamicCache, max_len: int, prefix_len: int
    ) -> tuple[StaticCache, DecodeBuffers]:
        if isinstance(prefill, _StaticPrefillCache):
            # Decode overwrites the next slot and excludes all later slots.
            assert self._buffers is not None
            return prefill.cache, self._buffers
        cache, buffers = self._ensure_decode_state(max_len)
        self._copy_dynamic_to_static(prefill, cache, prefix_len)
        return cache, buffers

    def _copy_dynamic_to_static(
        self, dyn: DynamicCache, static: StaticCache, prompt_len: int
    ) -> None:
        if self._profile_callback is None:
            self._copy_dynamic_to_static_impl(dyn, static, prompt_len)
            return
        with self._profile_section("cuda_graph.cache_copy_dynamic_to_static"):
            self._copy_dynamic_to_static_impl(dyn, static, prompt_len)

    def _copy_dynamic_to_static_impl(
        self, dyn: DynamicCache, static: StaticCache, prompt_len: int
    ) -> None:
        for layer_idx in range(self.num_layers):
            dyn_layer = dyn.layers[layer_idx]
            k, v = dyn_layer.keys, dyn_layer.values
            static_layer = static.layers[layer_idx]
            copy_kv = None if static_layer.is_sliding else self._copy_kv_layer
            if not static_layer.is_initialized:
                static_layer.lazy_initialization(k)
            elif copy_kv is None:
                static_layer.reset()
            if copy_kv is None:
                static_layer.keys[:, :, :prompt_len, :].copy_(k[:, :, :prompt_len, :])
                static_layer.values[:, :, :prompt_len, :].copy_(v[:, :, :prompt_len, :])
            else:
                copy_kv(
                    k,
                    v,
                    static_layer.keys,
                    static_layer.values,
                    prompt_len,
                    clear_unused=self._fused_decode is None,
                )

    def _profile_sync(self) -> None:
        if self._profile_callback is None or not torch.cuda.is_available():
            return
        try:
            if torch.cuda.is_current_stream_capturing():
                return
        except Exception:
            pass
        torch.cuda.synchronize()

    def _profile_section(self, name: str) -> _ProfileSection:
        return _ProfileSection(self, name)

    def _profile_start(self) -> float | None:
        if self._profile_callback is None:
            return None
        self._profile_sync()
        return time.perf_counter()

    def _profile_stop(self, name: str, start: float | None) -> None:
        callback = self._profile_callback
        if callback is None or start is None:
            return
        self._profile_sync()
        callback(name, time.perf_counter() - start)

    def _ensure_decode_state(self, max_len: int) -> tuple[StaticCache, DecodeBuffers]:
        max_len = self._reserve_len(max_len)
        cache = self._static_cache
        buffers = self._buffers
        cache_len = cache.max_cache_len if cache is not None else 0
        buffer_len = buffers.attention_mask.shape[1] if buffers is not None else 0
        if (
            cache is not None
            and buffers is not None
            and cache_len == buffer_len
            and cache_len >= max_len
        ):
            return cache, buffers
        if not self._runtime_capture_enabled:
            raise CudaGraphCaptureRequired(
                f"frozen CUDA graph cannot serve requested max_len={max_len}; "
                f"cache capacity={cache_len}, buffer capacity={buffer_len}"
            )

        # The attention mask spans the same slots as the KV cache. A graph captures both.
        capacity = max(max_len, cache_len, buffer_len)
        self.reset_graph()
        cache = StaticCache(config=self.text_config, max_cache_len=capacity)
        buffers = DecodeBuffers(
            input_ids=torch.zeros(1, 1, dtype=torch.long, device=self.device),
            attention_mask=torch.zeros(
                1, capacity, dtype=torch.long, device=self.device
            ),
            cache_position=torch.zeros(1, dtype=torch.long, device=self.device),
            position_ids=torch.zeros(3, 1, 1, dtype=torch.long, device=self.device),
        )
        self._static_cache, self._buffers = cache, buffers
        return cache, buffers

    def _reserve_len(self, max_len: int) -> int:
        bucket = self.graph_len_bucket
        if bucket <= 1:
            return int(max_len)
        max_len = int(max_len)
        return ((max_len + bucket - 1) // bucket) * bucket

    def _update_position_ids(
        self, buffers: DecodeBuffers, rope_deltas: torch.Tensor
    ) -> None:
        # Match thinker.forward's decode branch: position = cache_position[0] + rope_deltas
        # with seq_length=1 so every cell of [3,1,1] holds the same scalar.
        delta = buffers.cache_position[0] + rope_deltas.view(-1)[0]
        buffers.position_ids.copy_(
            delta.to(buffers.position_ids.dtype).expand_as(buffers.position_ids)
        )

    def _decode_forward(
        self,
        buffers: DecodeBuffers,
        static_cache: StaticCache,
        *,
        attention_mask_slice: torch.Tensor,
    ) -> torch.Tensor:
        if self._fused_decode is not None and not any(static_cache.is_sliding):
            return self._fused_decode(buffers, static_cache)
        if self.text_config._attn_implementation == "flashinfer":
            # An explicit 4D mask passes through Transformers' mask dispatch.
            attention_mask_slice = buffers.attention_mask[:, None, None, :].bool()
        # Call thinker (not thinker.model) so audio-merge / rope branches run
        # exactly as they would during HF generate. Passing position_ids ourselves
        # also avoids the ``cache_position[0] == 0`` host-side guard in
        # thinker.forward, which would otherwise break graph capture.
        out = self.thinker(
            input_ids=buffers.input_ids,
            attention_mask=attention_mask_slice,
            position_ids=buffers.position_ids,
            past_key_values=static_cache,
            cache_position=buffers.cache_position,
            use_cache=True,
            return_dict=True,
        )
        return out.logits

    def _capture_graph(
        self,
        *,
        buffers: DecodeBuffers,
        static_cache: StaticCache,
    ) -> None:
        with CUDA_GRAPH_CAPTURE_LOCK:
            with cuda_graph_warmup_stream(self.device):
                self._decode_forward(
                    buffers, static_cache, attention_mask_slice=buffers.attention_mask
                )

            self.reset_graph()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                logits = self._decode_forward(
                    buffers, static_cache, attention_mask_slice=buffers.attention_mask
                )
                torch.argmax(
                    logits[:, -1, :], dim=-1, keepdim=True, out=buffers.input_ids
                )
                if self._fused_decode is not None and not any(static_cache.is_sliding):
                    self._fused_decode.advance(buffers)
                else:
                    buffers.cache_position.add_(1)
                    buffers.position_ids.add_(1)
                    buffers.attention_mask.index_fill_(1, buffers.cache_position, 1)
                del logits
            self._graph = graph
            self._graph_max_len = int(buffers.attention_mask.shape[1])

    def _build_output(
        self, input_ids: torch.Tensor, generated: Sequence[int]
    ) -> torch.Tensor:
        prompt_len = input_ids.shape[1]
        total = prompt_len + len(generated)
        out = torch.empty(1, total, dtype=input_ids.dtype, device=self.device)
        out[:, :prompt_len] = input_ids
        if generated:
            out[0, prompt_len:] = torch.tensor(
                list(generated), dtype=input_ids.dtype, device=self.device
            )
        return out


__all__ = ["CudaGraphCaptureRequired", "CudaGraphDecoder"]
