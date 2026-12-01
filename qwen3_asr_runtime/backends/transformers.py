# coding=utf-8
from __future__ import annotations

from importlib.util import find_spec
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor

from ..audio_graph_runtime import AudioEncoderCoreCudaGraph
from ..decode_runtime import CudaGraphCaptureRequired, CudaGraphDecoder
from ..hf_qwen3_asr import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)
from ..flashinfer_attention import register_flashinfer
from ..fused_linears import patch_audio_qkv, patch_model_fused_linears
from ..fused_rmsnorm import patch_model_rmsnorms
from ..quant_linears import patch_model_quantized_linears
from ..spec_decode import spec_decode_generate
from ..utils import chunk_list
from .base import ASRRuntimeBackend

AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, exist_ok=True)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)

_UPSTREAM_DEFAULT_EOS_TOKEN_IDS = [151645, 151643]


class TransformersASRBackend(ASRRuntimeBackend):
    name = "transformers"

    def __init__(self, model: Any, processor: Any):
        self.model = model
        self.processor = processor

        self.device = getattr(model, "device", None)
        if self.device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        self.dtype = getattr(model, "dtype", torch.float32)
        self._cuda_graph_decoder: Optional[CudaGraphDecoder] = None
        self._audio_cuda_graph_runtime: Optional[AudioEncoderCoreCudaGraph] = None

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str, **kwargs
    ) -> "TransformersASRBackend":
        if "attn_implementation" not in kwargs:
            default_attn = cls._default_attn_implementation(kwargs.get("device_map"))
            if default_attn is not None:
                kwargs["attn_implementation"] = default_attn

        cuda_graph = bool(kwargs.pop("cuda_graph", False))
        audio_cuda_graph = bool(kwargs.pop("audio_cuda_graph", False))
        cuda_graph_len_bucket = int(kwargs.pop("cuda_graph_len_bucket", 1))
        use_flashinfer = bool(kwargs.pop("flashinfer", False))
        use_fused_rmsnorm = bool(kwargs.pop("fused_rmsnorm", False))
        use_fused_linears = bool(kwargs.pop("fused_linears", False))
        use_audio_qkv_fusion = bool(kwargs.pop("audio_qkv_fusion", False))
        use_quantized_linears = bool(kwargs.pop("quantized_linears", False))
        use_packed_vocabulary = bool(kwargs.pop("packed_vocabulary", False))
        if "quantized_linear_components" in kwargs:
            raise RuntimeError(
                "quantized_linear_components was removed; W8A16 now always uses qkv and gate_up."
            )
        if use_quantized_linears and not use_fused_linears:
            raise RuntimeError("quantized_linears=True requires fused_linears=True")
        if use_packed_vocabulary and not (
            cuda_graph and use_flashinfer and use_fused_rmsnorm and use_fused_linears
        ):
            raise ValueError(
                "packed_vocabulary=True requires cuda_graph, flashinfer, fused_rmsnorm, and fused_linears"
            )

        if use_flashinfer:
            if not register_flashinfer("flashinfer"):
                raise RuntimeError(
                    "flashinfer is not installed; install dependencies with `uv sync --python 3.12`"
                )
            kwargs["attn_implementation"] = "flashinfer"

        model = AutoModel.from_pretrained(pretrained_model_name_or_path, **kwargs)
        # Upstream-style loading does not propagate top-level attn_implementation
        # into the nested thinker configs. Keep that behavior for normal paths;
        # FlashInfer is opt-in and must be propagated explicitly to take effect.
        if use_flashinfer:
            cls._configure_flashinfer_attention(model)
        if use_fused_rmsnorm:
            patched = patch_model_rmsnorms(model)
            if patched == 0:
                raise RuntimeError("fused_rmsnorm=True but no RMSNorm modules found")
        if use_fused_linears:
            summary = patch_model_fused_linears(model)
            if summary["attn_fused"] == 0 and summary["mlp_fused"] == 0:
                raise RuntimeError("fused_linears=True but no layers were fused")
        if use_audio_qkv_fusion:
            patch_audio_qkv(model.thinker.audio_tower)
        if use_quantized_linears:
            summary = patch_model_quantized_linears(model)
            if summary["qkv"] == 0 and summary["gate_up"] == 0:
                raise RuntimeError(
                    "quantized_linears=True but no linears were quantized"
                )
        cls._prepare_inference_only_model(model)
        if use_fused_linears or use_quantized_linears or use_audio_qkv_fusion:
            cls._release_patch_time_cuda_cache(model)
        processor = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path,
            fix_mistral_regex=True,
        )
        backend = cls(model=model, processor=processor)
        if audio_cuda_graph:
            backend.enable_audio_cuda_graph()
        if cuda_graph:
            backend.enable_cuda_graph(graph_len_bucket=cuda_graph_len_bucket)
        if use_packed_vocabulary:
            decoder = backend._cuda_graph_decoder
            if decoder is None or decoder._fused_decode is None:
                raise ValueError(
                    "packed_vocabulary=True requires the SM120 BF16 decoder"
                )
            from ..cuda_packed_vocabulary import pack_tied_vocabulary

            if not pack_tied_vocabulary(model.thinker):
                raise RuntimeError("could not pack the tied Qwen3-ASR-1.7B vocabulary")
        return backend

    def enable_audio_cuda_graph(self) -> None:
        if self._audio_cuda_graph_runtime is not None:
            return
        try:
            device_type = torch.device(self.device).type
        except (TypeError, RuntimeError):
            device_type = None
        if device_type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("audio_cuda_graph=True requires CUDA")
        thinker = getattr(self.model, "thinker", None)
        audio_tower = getattr(thinker, "audio_tower", None)
        if audio_tower is None:
            raise RuntimeError("audio_cuda_graph requires model.thinker.audio_tower")
        runtime = AudioEncoderCoreCudaGraph(audio_tower)
        audio_tower._forward_encoder_core = runtime
        self._audio_cuda_graph_runtime = runtime

    def enable_cuda_graph(self, *, graph_len_bucket: int = 1) -> None:
        if self._cuda_graph_decoder is None:
            self._cuda_graph_decoder = CudaGraphDecoder(
                self.model.thinker, graph_len_bucket=graph_len_bucket
            )

    def freeze_cuda_graph_capture(self) -> None:
        if self._cuda_graph_decoder is not None:
            self._cuda_graph_decoder.freeze_runtime_capture()
        if self._audio_cuda_graph_runtime is not None:
            self._audio_cuda_graph_runtime.freeze_runtime_capture()

    def _prepare_realtime_cuda_stream(self) -> torch.cuda.Stream | None:
        decoder = self._cuda_graph_decoder
        if (
            decoder is None
            or decoder._fused_decode is None
            or self._audio_cuda_graph_runtime is None
            or type(decoder.thinker.model.layers[0].self_attn.qkv_proj)
            is not torch.nn.Linear
        ):
            return None

        from ..cuda_packed_vocabulary import pack_tied_vocabulary

        if not pack_tied_vocabulary(decoder.thinker, short_prefill=True):
            return None
        tower = decoder.thinker.audio_tower
        for conv in (tower.conv2d1, tower.conv2d2, tower.conv2d3):
            torch.nn.utils.convert_conv2d_weight_memory_format(
                conv, torch.channels_last
            )
        stream = torch.cuda.Stream(device=decoder.device)
        stream.wait_stream(torch.cuda.current_stream(decoder.device))
        return stream

    def _prewarm_realtime_start(
        self, *, prompt: str, step_samples: int, unfixed_steps: int
    ) -> None:
        from ..hf_qwen3_asr.modeling_qwen3_asr import _get_feat_extract_output_lengths
        from ..live_start_cuda import TextPrefillCudaGraphs

        decoder = self._cuda_graph_decoder
        audio = self._audio_cuda_graph_runtime
        assert decoder is not None and audio is not None
        tower = self.model.thinker.audio_tower
        hop = self.processor.feature_extractor.hop_length
        step_frames, remainder = divmod(step_samples, hop)
        if tower.n_window != 50 or remainder:
            return

        sizes = set()
        draft_sizes = set()
        draft_width = 3
        for step in range(1, unfixed_steps + 1):
            inputs = self.processor(
                text=[prompt],
                audio=[np.zeros(step * step_samples, dtype=np.float32)],
                return_tensors="pt",
                padding=True,
            )
            size = inputs["input_ids"].size(1)
            sizes.add(size)
            if step > 1:
                draft_sizes.add(size + draft_width)
        if sizes:
            # Cover partial chunks within the next power-of-two staging size.
            minimum = min(sizes) - _get_feat_extract_output_lengths(step_frames) + 1
            maximum = 1 << (max(sizes | draft_sizes) - 1).bit_length()
            sizes.update(range(minimum, maximum + 1))
        graphs = TextPrefillCudaGraphs.install(
            decoder, audio, tuple(sorted(sizes | draft_sizes))
        )
        if graphs is not None and draft_sizes.issubset(graphs.graphs):
            self._early_draft_width = draft_width
        audio.prewarm_single_window_shapes(
            tuple(
                _get_feat_extract_output_lengths(frames)
                for frames in range(step_frames, tower.n_window_infer + 1, step_frames)
            )
        )

    def prewarm_cuda_graph(
        self, *, prompt: str, wav: np.ndarray, max_new_tokens: int
    ) -> bool:
        if self._cuda_graph_decoder is None and self._audio_cuda_graph_runtime is None:
            return False
        self.infer_with_prompts(
            [prompt],
            [wav],
            max_inference_batch_size=1,
            max_new_tokens=int(max_new_tokens),
        )
        self.freeze_cuda_graph_capture()
        return True

    def reset_decode_runtime(self) -> None:
        if self._cuda_graph_decoder is not None:
            self._cuda_graph_decoder.reset_runtime()
        if self._audio_cuda_graph_runtime is not None:
            self._audio_cuda_graph_runtime.reset_runtime()

    def eval(self) -> None:
        if hasattr(self.model, "eval"):
            self.model.eval()

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
    ) -> str:
        return self.processor.apply_chat_template(
            list(messages),
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
        )

    def encode_text(self, text: str) -> List[int]:
        return list(self.processor.tokenizer.encode(text))

    def decode_text(self, token_ids: Sequence[int]) -> str:
        return self.processor.tokenizer.decode(list(token_ids))

    @torch.inference_mode()
    def infer_streaming_with_draft(
        self,
        prompt: str,
        wav: np.ndarray,
        draft_ids: Sequence[int],
        *,
        max_new_tokens: int,
        stats: dict[str, int] | None = None,
    ) -> str:
        """Speculative streaming decode. Returns decoded text after the prompt.

        ``draft_ids`` must be the tokenization of the text that would be added
        onto ``prompt`` as a rollback prefix. Encoder is run once for
        ``prompt + draft``; accepted draft tokens skip the per-token decode
        loop. When ``cuda_graph`` is also enabled the tail decode runs through
        the captured CUDA graph via
        :meth:`CudaGraphDecoder.generate_with_draft`. Not byte-identical under
        bf16; see ``spec_decode.py`` docstring.
        """
        inputs = self.processor(
            text=[prompt], audio=[wav], return_tensors="pt", padding=True
        )
        inputs = self._move_inputs(
            inputs, keep_feature_mask_on_cpu=self._cuda_graph_decoder is not None
        )
        prompt_len = int(inputs["input_ids"].shape[1])
        draft = list(draft_ids)
        if self._cuda_graph_decoder is not None:
            try:
                sequences = self._cuda_graph_decoder.generate_with_draft(
                    input_ids=inputs["input_ids"],
                    input_features=inputs.get("input_features"),
                    attention_mask=inputs["attention_mask"],
                    feature_attention_mask=inputs.get("feature_attention_mask"),
                    draft_ids=draft,
                    max_new_tokens=int(max_new_tokens),
                    stats=stats,
                )
            except CudaGraphCaptureRequired:
                inputs = self._move_inputs(inputs)
                sequences = spec_decode_generate(
                    self.model.thinker,
                    input_ids=inputs["input_ids"],
                    input_features=inputs.get("input_features"),
                    attention_mask=inputs["attention_mask"],
                    feature_attention_mask=inputs.get("feature_attention_mask"),
                    draft_ids=draft,
                    max_new_tokens=int(max_new_tokens),
                    stats=stats,
                )
        else:
            sequences = spec_decode_generate(
                self.model.thinker,
                input_ids=inputs["input_ids"],
                input_features=inputs.get("input_features"),
                attention_mask=inputs["attention_mask"],
                feature_attention_mask=inputs.get("feature_attention_mask"),
                draft_ids=draft,
                max_new_tokens=int(max_new_tokens),
                stats=stats,
            )
        decoded = self.processor.batch_decode(
            sequences[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0] if decoded else ""

    @torch.inference_mode()
    def infer_with_prompts(
        self,
        prompts: List[str],
        wavs: List[np.ndarray],
        *,
        max_inference_batch_size: int,
        max_new_tokens: int,
    ) -> List[str]:
        if not prompts:
            return []

        outs: List[str] = []
        batch_size = (
            max_inference_batch_size if max_inference_batch_size >= 0 else len(prompts)
        )

        for prompt_batch, wav_batch in zip(
            chunk_list(prompts, batch_size), chunk_list(wavs, batch_size)
        ):
            inputs = self.processor(
                text=prompt_batch, audio=wav_batch, return_tensors="pt", padding=True
            )
            graph_decoder = self._cuda_graph_decoder if len(prompt_batch) == 1 else None
            inputs = self._move_inputs(
                inputs, keep_feature_mask_on_cpu=graph_decoder is not None
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            if graph_decoder is not None:
                try:
                    sequences = graph_decoder.generate(
                        input_ids=inputs["input_ids"],
                        input_features=inputs.get("input_features"),
                        attention_mask=inputs["attention_mask"],
                        feature_attention_mask=inputs.get("feature_attention_mask"),
                        max_new_tokens=max_new_tokens,
                    )
                except CudaGraphCaptureRequired:
                    outputs = self._generate_with_hf(
                        self._move_inputs(inputs), max_new_tokens=max_new_tokens
                    )
                    sequences = (
                        outputs.sequences if hasattr(outputs, "sequences") else outputs
                    )
            else:
                outputs = self._generate_with_hf(inputs, max_new_tokens=max_new_tokens)
                sequences = (
                    outputs.sequences if hasattr(outputs, "sequences") else outputs
                )
            decoded = self.processor.batch_decode(
                sequences[:, prompt_len:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            outs.extend(list(decoded))
        return outs

    def _move_inputs(
        self, inputs: Any, *, keep_feature_mask_on_cpu: bool = False
    ) -> Any:
        if not hasattr(inputs, "items"):
            if self.device is not None:
                inputs = inputs.to(self.device)
            if self.dtype is not None:
                inputs = inputs.to(self.dtype)
            return inputs

        async_graph_inputs = (
            keep_feature_mask_on_cpu
            and self.device is not None
            and torch.device(self.device).type == "cuda"
        )
        for key, value in list(inputs.items()):
            if not torch.is_tensor(value) or (
                keep_feature_mask_on_cpu and key == "feature_attention_mask"
            ):
                continue
            kwargs: Dict[str, Any] = {}
            if self.device is not None:
                kwargs["device"] = self.device
            if self.dtype is not None and torch.is_floating_point(value):
                kwargs["dtype"] = self.dtype
            if async_graph_inputs and value.device.type == "cpu":
                # Cast on the host to avoid a temporary CUDA tensor during upload.
                if "dtype" in kwargs:
                    value = value.to(dtype=kwargs.pop("dtype"))
                inputs[key] = value.pin_memory().to(**kwargs, non_blocking=True)
            elif kwargs:
                inputs[key] = value.to(**kwargs)
        return inputs

    def _generate_with_hf(self, inputs: Any, *, max_new_tokens: int) -> Any:
        return self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            logits_to_keep=1,
            **self._resolve_generation_token_kwargs(self.model, self.processor),
        )

    @classmethod
    def _resolve_generation_token_kwargs(
        cls, model: Any, processor: Any
    ) -> Dict[str, int]:
        tokenizer = getattr(processor, "tokenizer", None)
        thinker = getattr(model, "thinker", None)
        model_config = getattr(model, "config", None)
        thinker_config = getattr(thinker, "config", None)

        for source in (
            tokenizer,
            getattr(model, "generation_config", None),
            model_config,
            getattr(thinker, "generation_config", None),
            thinker_config,
            getattr(model_config, "thinker_config", None),
            getattr(thinker_config, "text_config", None),
        ):
            value = cls._first_token_id(getattr(source, "pad_token_id", None))
            if value is not None:
                return {"pad_token_id": value}

        for source in (
            getattr(model, "generation_config", None),
            model_config,
            getattr(thinker, "generation_config", None),
            thinker_config,
            getattr(model_config, "thinker_config", None),
            getattr(thinker_config, "text_config", None),
            tokenizer,
        ):
            value = cls._first_token_id(getattr(source, "eos_token_id", None))
            if value is not None:
                return {"pad_token_id": value}

        return {"pad_token_id": _UPSTREAM_DEFAULT_EOS_TOKEN_IDS[0]}

    @staticmethod
    def _first_token_id(value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if value is None:
            return None
        return int(value)

    @staticmethod
    def _default_attn_implementation(device_map: Any = None) -> Optional[str]:
        if find_spec("flash_attn") is None and find_spec("flash_attn_2_cuda") is None:
            return None
        if torch.cuda.is_available():
            return "flash_attention_2"
        if device_map is not None and "cuda" in str(device_map).lower():
            return "flash_attention_2"
        return None

    @classmethod
    def _configure_flashinfer_attention(cls, model: Any) -> None:
        # The custom "flashinfer" entry only uses a FlashInfer kernel for
        # single-token text decode; prefill and audio attention fall back to
        # SDPA without switching the model into Transformers' heavier direct
        # SDPA/FA2 dispatch paths.
        thinker = getattr(model, "thinker", None)
        model_config = getattr(model, "config", None)
        root_thinker_config = getattr(model_config, "thinker_config", None)
        thinker_config = getattr(thinker, "config", None)

        for config in (
            root_thinker_config,
            thinker_config,
            getattr(root_thinker_config, "text_config", None),
            getattr(thinker_config, "text_config", None),
            getattr(getattr(thinker, "model", None), "config", None),
            getattr(root_thinker_config, "audio_config", None),
            getattr(thinker_config, "audio_config", None),
            getattr(getattr(thinker, "audio_tower", None), "config", None),
        ):
            if config is not None:
                config._attn_implementation = "flashinfer"

    @staticmethod
    def _prepare_inference_only_model(model: Any) -> None:
        if hasattr(model, "eval"):
            model.eval()
        if hasattr(model, "requires_grad_"):
            model.requires_grad_(False)

    @staticmethod
    def _release_patch_time_cuda_cache(model: Any) -> None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            return
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
