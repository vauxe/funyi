# coding=utf-8
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers.generation.stopping_criteria import (
    EosTokenCriteria,
    MaxLengthCriteria,
)

import qwen3_asr_runtime.translation as translation_module
from qwen3_asr_runtime.translation import (
    DEFAULT_HYMT_ATTN_IMPLEMENTATION,
    DEFAULT_HYMT_DECODE_BACKEND,
    DEFAULT_HYMT_FUSED_RMSNORM,
    DEFAULT_HYMT_MAX_NEW_TOKENS,
    DEFAULT_HYMT_MODEL,
    DEFAULT_HYMT_W8A16,
    HYMTGenerationConfig,
    HYMTTranslator,
    _attention_mask_for_step,
    _build_static_sdpa_attention_masks,
    build_hymt_prompt,
    _fast_stop_eos_token_ids,
    _model_commit_hash,
    _normalize_model_revision,
    _resolve_model_path,
    _snapshot_commit_from_path,
)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []
        self.decoded_ids: list[int] = []
        self.template_calls = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_tensors: str,
    ) -> torch.Tensor:
        self.template_calls += 1
        self.messages = list(messages)
        self.tokenize = tokenize
        self.add_generation_prompt = add_generation_prompt
        self.return_tensors = return_tensors
        return torch.tensor([[10, 11, 12]], dtype=torch.long)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        self.decoded_ids = [int(item) for item in token_ids]
        self.skip_special_tokens = skip_special_tokens
        outputs = {
            (21, 22): " translated text ",
            (31, 32): " second translated ",
        }
        return outputs.get(tuple(self.decoded_ids), " translated text ")


class VariableLengthTokenizer(FakeTokenizer):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_tensors: str,
    ) -> torch.Tensor:
        self.template_calls += 1
        self.messages = list(messages)
        self.tokenize = tokenize
        self.add_generation_prompt = add_generation_prompt
        self.return_tensors = return_tensors
        content = str(messages[0]["content"])
        if "second" in content:
            return torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        return torch.tensor([[10, 11]], dtype=torch.long)


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.generate_kwargs: dict[str, object] = {}
        self.input_ids: torch.Tensor | None = None

    def generate(self, *, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        self.generate_kwargs = dict(kwargs)
        self.input_ids = input_ids.detach().cpu()
        suffix = torch.tensor(
            [[21, 22], [31, 32]], dtype=torch.long, device=input_ids.device
        )[: input_ids.shape[0]]
        return torch.cat([input_ids, suffix], dim=1)


class FakeHunyuanModel(FakeModel):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="hunyuan_v1_dense")
        self.model = SimpleNamespace(
            rotary_emb=SimpleNamespace(
                rope_type="dynamic",
                max_seq_len_cached=262144,
                original_max_seq_len=262144,
                config=SimpleNamespace(max_position_embeddings=262144),
            )
        )


class TestTranslationPrompt:
    def test_prompt_uses_one_template_for_chinese_source_text(self) -> None:
        prompt = build_hymt_prompt("今天天气很好。", target_language="English")

        assert "Translate the following segment into English" in prompt
        assert "keeping the original format" in prompt
        assert "今天天气很好。" in prompt

    def test_prompt_uses_one_template_for_non_chinese_pair(self) -> None:
        prompt = build_hymt_prompt(
            "It is on the house.", target_language="German", source_language="English"
        )

        assert "Translate the following segment into German" in prompt
        assert "without additional explanation" in prompt
        assert "It is on the house." in prompt

    def test_prompt_does_not_branch_by_source_language(self) -> None:
        prompt_en = build_hymt_prompt(
            "hello", target_language="Japanese", source_language="English"
        )
        prompt_zh = build_hymt_prompt(
            "hello", target_language="Japanese", source_language="Chinese"
        )

        assert prompt_en == prompt_zh


class TestHYMTTranslator:
    def test_default_model_is_hymt3_with_optimized_decode(self) -> None:
        assert DEFAULT_HYMT_MODEL == "tencent/Hy-MT3-1.8B"
        assert DEFAULT_HYMT_DECODE_BACKEND == "fixed_mask"
        assert not DEFAULT_HYMT_W8A16
        assert DEFAULT_HYMT_FUSED_RMSNORM

    def test_injected_model_uses_default_optimization_profile(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        with (
            mock.patch(
                "qwen3_asr_runtime.quant_linears.patch_linears_w8a16",
                return_value=2,
            ) as patch_w8a16,
            mock.patch(
                "qwen3_asr_runtime.fused_rmsnorm.patch_model_rmsnorms",
                return_value=3,
            ) as patch_rmsnorm,
        ):
            translator = HYMTTranslator(
                "fake-model", device="cpu", model=model, tokenizer=tokenizer
            )

        assert translator.decode_backend == DEFAULT_HYMT_DECODE_BACKEND
        assert translator.w8a16 is DEFAULT_HYMT_W8A16
        assert translator.fused_rmsnorm is DEFAULT_HYMT_FUSED_RMSNORM
        patch_w8a16.assert_not_called()
        patch_rmsnorm.assert_called_once()
        assert translator.w8a16_patch_count == 0
        assert translator.fused_rmsnorm_patch_count == 3

    def test_pinned_transformers_has_native_hymt3_model_mapping(self) -> None:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        )

        assert CONFIG_MAPPING_NAMES["hunyuan_v1_dense"] == "HunYuanDenseV1Config"
        assert (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["hunyuan_v1_dense"]
            == "HunYuanDenseV1ForCausalLM"
        )

    def test_default_attention_implementation_is_sdpa(self) -> None:
        assert DEFAULT_HYMT_ATTN_IMPLEMENTATION == "sdpa"

    def test_default_max_new_tokens_matches_asr_default(self) -> None:
        assert DEFAULT_HYMT_MAX_NEW_TOKENS == 512
        assert HYMTGenerationConfig().max_new_tokens == DEFAULT_HYMT_MAX_NEW_TOKENS

    def test_default_generation_is_greedy(self) -> None:
        assert not HYMTGenerationConfig().do_sample

    def test_model_load_uses_default_attention_implementation(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        with (
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as from_tokenizer,
            mock.patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ) as from_model,
            mock.patch(
                "qwen3_asr_runtime.translation._resolve_model_path",
                return_value="fake-model",
            ),
        ):
            HYMTTranslator("fake-model", device="cpu", w8a16=False, fused_rmsnorm=False)

        from_tokenizer.assert_called_once()
        from_model.assert_called_once()
        assert from_tokenizer.call_args.kwargs["trust_remote_code"] is False
        assert from_model.call_args.kwargs["trust_remote_code"] is False
        assert (
            from_model.call_args.kwargs["attn_implementation"]
            == DEFAULT_HYMT_ATTN_IMPLEMENTATION
        )

    def test_model_load_forwards_revision_and_records_commit(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        model.config = SimpleNamespace(_commit_hash="commit456")  # type: ignore[attr-defined]
        with (
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as from_tokenizer,
            mock.patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ) as from_model,
            mock.patch(
                "qwen3_asr_runtime.translation._resolve_model_path",
                return_value="org/model",
            ),
        ):
            translator = HYMTTranslator(
                "org/model",
                device="cpu",
                model_revision=" abc123 ",
                local_files_only=False,
                w8a16=False,
                fused_rmsnorm=False,
            )

        assert translator.model_revision == "abc123"
        assert translator.resolved_model_commit == "commit456"
        assert from_tokenizer.call_args.kwargs["revision"] == "abc123"
        assert from_model.call_args.kwargs["revision"] == "abc123"

    def test_translate_decodes_only_generated_tokens(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            generation_config=HYMTGenerationConfig(
                max_new_tokens=5,
                do_sample=False,
            ),
            model=model,
            tokenizer=tokenizer,
        )

        text = translator.translate(
            "It is on the house.", target_language="Chinese", max_new_tokens=7
        )
        result = translator.profile_translate(
            "It is on the house.", target_language="Chinese", max_new_tokens=7
        )

        assert text == "translated text"
        assert result.text == "translated text"
        assert result.prompt_tokens == 3
        assert result.generated_tokens == 2
        assert tokenizer.decoded_ids == [21, 22]
        assert tokenizer.add_generation_prompt
        assert model.generate_kwargs["max_new_tokens"] == 7
        assert not model.generate_kwargs["do_sample"]
        assert model.generate_kwargs["cache_implementation"] == "static"
        assert model.generate_kwargs["logits_to_keep"] == 1
        assert "custom_generate" not in model.generate_kwargs
        assert model.generate_kwargs["top_k"] == 50
        assert model.generate_kwargs["top_p"] == 1.0
        assert model.generate_kwargs["temperature"] == 1.0

    def test_generate_backend_can_use_hf_generate(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            decode_backend="generate",
            w8a16=False,
            fused_rmsnorm=False,
            generation_config=HYMTGenerationConfig(max_new_tokens=5),
            model=model,
            tokenizer=tokenizer,
        )
        translator.translate("hello", target_language="Chinese")

        assert translator.decode_backend == "generate"
        assert "custom_generate" not in model.generate_kwargs

    def test_fixed_mask_backend_can_be_enabled(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            decode_backend="fixed_mask",
            w8a16=False,
            fused_rmsnorm=False,
            generation_config=HYMTGenerationConfig(max_new_tokens=5),
            model=model,
            tokenizer=tokenizer,
        )
        translator._can_use_fixed_mask_decode = lambda kwargs: True  # type: ignore[method-assign]

        translator.translate("hello", target_language="Chinese")

        assert translator.decode_backend == "fixed_mask"
        assert (
            model.generate_kwargs["custom_generate"]
            is translation_module._hymt_fixed_mask_generate
        )

    def test_load_disables_hymt_noop_dynamic_rope_update(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeHunyuanModel()
        rotary = model.model.rotary_emb

        HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            model=model,
            tokenizer=tokenizer,
        )

        assert rotary.rope_type == "default"
        assert rotary._hymt_original_rope_type == "dynamic"

    def test_warmup_skips_empty_texts(self) -> None:
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            generation_config=HYMTGenerationConfig(),
            model=FakeModel(),
            tokenizer=FakeTokenizer(),
        )

        results = translator.warmup(
            ["", " first ", "second"], target_language="Chinese", max_new_tokens=4
        )

        assert len(results) == 2
        assert [result.text for result in results] == [
            "translated text",
            "translated text",
        ]

    def test_translate_list_processes_each_prompt_individually(self) -> None:
        model = FakeModel()
        tokenizer = VariableLengthTokenizer()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            model=model,
            tokenizer=tokenizer,
        )

        def generate_one(*, input_ids, **kwargs):
            assert "attention_mask" not in kwargs
            assert input_ids.shape[0] == 1
            suffix = [[21, 22]] if input_ids.shape[1] == 2 else [[31, 32]]
            return torch.cat((input_ids, input_ids.new_tensor(suffix)), dim=1)

        with mock.patch.object(model, "generate", side_effect=generate_one) as generate:
            results = translator.profile_translate_batch(
                ["first", "", "second"], target_language="Chinese", max_new_tokens=4
            )

        assert [result.text for result in results] == [
            "translated text",
            "",
            "second translated",
        ]
        assert [result.prompt_tokens for result in results] == [2, 0, 4]
        assert [result.generated_tokens for result in results] == [2, 0, 2]
        assert tokenizer.template_calls == 2
        assert [
            call.kwargs["input_ids"].tolist() for call in generate.call_args_list
        ] == [[[10, 11]], [[10, 11, 12, 13]]]


class TestHYMTFixedMaskDecode:
    def test_qkv_separated_rows_use_original_dense_weights(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_bf16_weights import PackedBF16Rows

        scales = (2 ** (torch.arange(3072, device="cuda") % 4)).bfloat16()
        weight = scales[:, None].expand(-1, 2048).contiguous()
        weight[3, -1] = 2**24
        weight[18, -1] = -(2**24)
        weight[3070, -1] = 2**24
        hidden = weight.new_zeros((1, 2048))
        hidden[0, 0] = 2**24
        hidden[0, 8] = 1
        hidden[0, 32] = 2
        hidden[0, 512] = -(2**24)
        hidden[0, -1] = 1

        (baseline,) = PackedBF16Rows.try_pack_many((weight,))
        (separated,) = PackedBF16Rows.try_pack_many((weight,), separate_dense_rows=True)
        assert baseline is not None
        assert separated is not None and separated.rows_separated
        assert separated.dense_rows is None
        assert torch.equal(separated.mantissas, baseline.mantissas)
        assert torch.equal(separated.exponents, baseline.exponents)
        torch.testing.assert_close(
            separated.project(hidden, weight),
            baseline.project(hidden, weight),
            rtol=0,
            atol=0,
        )

    def test_attention_output_packs_dense_rows_in_original_order(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_bf16_weights import PackedBF16Rows

        scales = (2 ** (torch.arange(2048, device="cuda") % 4)).bfloat16()
        weight = scales[:, None].expand(-1, 2048).contiguous()
        weight[::5, -1] = 2**24
        hidden = weight.new_zeros((1, 2048))
        hidden[0, 0] = 2**24
        hidden[0, 8] = 1
        hidden[0, 32] = 2
        hidden[0, 512] = -(2**24)

        (ordered,) = PackedBF16Rows.try_pack_many((weight,), separate_dense_rows=True)
        assert ordered is not None
        torch.testing.assert_close(ordered.dense_rows, weight[::5].view(torch.int32))
        expected = (scales * 2)[None, :]
        torch.testing.assert_close(
            ordered.project(hidden, weight), expected, rtol=0, atol=0
        )
        with mock.patch.object(torch, "empty_like", side_effect=torch.OutOfMemoryError):
            (mixed,) = PackedBF16Rows.try_pack_many((weight,), separate_dense_rows=True)
        assert mixed is not None and mixed.dense_rows is None
        torch.testing.assert_close(
            mixed.project(hidden, weight), expected, rtol=0, atol=0
        )
        weight[::5, -1] = scales[::5]
        (all_compact,) = PackedBF16Rows.try_pack_many(
            (weight,), separate_dense_rows=True
        )
        assert all_compact is not None
        assert (
            all_compact.dense_rows is not None and all_compact.dense_rows.numel() == 0
        )
        torch.testing.assert_close(
            all_compact.project(hidden, weight), expected, rtol=0, atol=0
        )

    def test_packed_gate_up_preserves_fp32_reduction_order(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_bf16_weights import PackedBF16Rows

        weight = torch.ones((8, 2048), device="cuda", dtype=torch.bfloat16)
        (packed,) = PackedBF16Rows.try_pack_many((weight,), column_groups=4)
        assert packed is not None
        hidden = weight.new_zeros((1, 2048))
        hidden[0, 0] = 2**24
        hidden[0, 8] = 1
        hidden[0, 128] = -(2**24)
        torch.testing.assert_close(
            packed.gate_up(hidden, weight), weight.new_zeros((1, 4))
        )

        hidden[0, 8] = 0
        hidden[0, 32] = 1
        expected = torch.nn.functional.silu(
            torch.ones((1, 4), device="cuda")
        ).bfloat16()
        torch.testing.assert_close(
            packed.gate_up(hidden, weight), expected, rtol=0, atol=0
        )

    def test_ordered_gate_pairs_preserve_raw_fallback_and_output_order(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime import translation_bf16_weights as weights

        pairs = 6144
        rows = torch.arange(2 * pairs, device="cuda")
        scale = (2 ** (rows % 4)).bfloat16()
        weight = scale[:, None].expand(-1, 2048).contiguous()
        weight[3, -1] = 2**24
        weight[pairs + 17, -1] = 2**24
        weight[pairs - 5, 700] = -(2**24)
        hidden = weight.new_zeros((1, 2048))
        hidden[0, 0] = 2**24
        hidden[0, 8] = 1
        hidden[0, 32] = 2
        hidden[0, 128] = -(2**24)

        with mock.patch.object(
            weights, "_order_full_rows", side_effect=torch.OutOfMemoryError
        ):
            (mixed,) = weights.PackedBF16Rows.try_pack_many(
                (weight,), column_groups=4, order_full_rows=True
            )
        (ordered,) = weights.PackedBF16Rows.try_pack_many(
            (weight,), column_groups=4, order_full_rows=True
        )
        assert mixed is not None and mixed.row_order is None
        assert ordered is not None and ordered.full_rows == pairs - 3
        assert ordered.row_order is not None
        torch.testing.assert_close(
            ordered.row_order[-3:],
            rows.new_tensor([3, 17, pairs - 5], dtype=torch.int32),
        )
        torch.testing.assert_close(
            ordered.gate_up(hidden, weight),
            mixed.gate_up(hidden, weight),
            rtol=0,
            atol=0,
        )

    def test_ordered_down_rows_mixed_and_full_tiles_match(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_bf16_weights import PackedBF16Rows

        scales = (2 ** (torch.arange(2048, device="cuda") % 4)).bfloat16()
        weight = scales[:, None].expand(-1, 6144).contiguous()
        weight[3, -1] = 2**24
        weight[19, 1600] = 2**24
        weight[-7, 99] = -(2**24)
        hidden = weight.new_zeros((1, 6144))
        hidden[0, 0] = 2**24
        hidden[0, 1] = 1
        hidden[0, 8] = 1
        hidden[0, 1024] = -(2**24)
        hidden[0, 2048 + 32] = 2

        (mixed,) = PackedBF16Rows.try_pack_many((weight,), column_groups=6)
        (ordered,) = PackedBF16Rows.try_pack_many(
            (weight,), column_groups=6, order_full_rows=True
        )
        assert mixed is not None
        assert ordered is not None and ordered.full_rows == 2045
        assert ordered.row_order is not None
        torch.testing.assert_close(
            ordered.project(hidden, weight),
            mixed.project(hidden, weight),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            ordered.project(hidden, weight), (scales * 4)[None, :], rtol=0, atol=0
        )

    def test_prefill_residual_reduces_all_splits_before_rounding(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_cuda import _normalize_residual

        length, width = 32, 2048
        rows = torch.arange(length, device="cuda", dtype=torch.float32)
        hidden = (
            (rows[:, None] / 32).expand(length, width).contiguous().bfloat16()[None]
        )
        partials = hidden.new_zeros((8, length, width), dtype=torch.float32)
        partials[0].fill_(2**24)
        partials[1].copy_(torch.arange(width, device="cuda") % 8 / 8)
        partials[2].fill_(-(2**24))
        partials[4].fill_(0.5)
        partials[5].fill_(0.25)
        partials[6].fill_(-0.125)
        partials[7].fill_(0.125)
        norm = SimpleNamespace(weight=hidden.new_ones(width), variance_epsilon=1e-5)
        index = torch.tensor([17], device="cuda")

        for splits in (4, 8):
            even = partials[0] + partials[2]
            odd = partials[1] + partials[3]
            if splits == 8:
                even = (even + partials[4]) + partials[6]
                odd = (odd + partials[5]) + partials[7]
            update = (even + odd).bfloat16()[None]
            expected, expected_residual = _normalize_residual(
                norm, hidden, update, round_norm=True, keep_residual=True
            )
            actual, residual = _normalize_residual(
                norm,
                hidden,
                partials[:splits],
                round_norm=True,
                keep_residual=True,
                split_update=True,
            )
            selected, _ = _normalize_residual(
                norm,
                hidden,
                partials[:splits],
                round_norm=True,
                split_update=True,
                last_index=index,
            )
            assert torch.equal(expected_residual, residual)
            assert torch.equal(expected, actual)
            assert torch.equal(expected.index_select(1, index), selected)

    def test_prefill_gate_up_covers_full_and_partial_token_tiles(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_cuda import _prefill_bf16_gate_up

        eye = torch.eye(64, device="cuda", dtype=torch.bfloat16)
        projection = SimpleNamespace(
            weight=torch.cat((eye, eye.roll(-1, dims=1))),
            in_features=64,
            out_features=128,
        )
        for length in (48, 96):
            inputs = (torch.arange(length * 64, device="cuda") % 11 - 5).view(
                1, length, 64
            ).bfloat16() / 4
            expected = torch.nn.functional.silu(inputs) * inputs.roll(1, dims=-1)
            actual = _prefill_bf16_gate_up(projection, inputs)
            assert torch.equal(expected, actual)

    def test_prefill_qkv_partials_match_standalone_reduction(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_cuda import _prefill_qkv

        size, width, heads, kv_heads = 32, 128, 16, 4
        columns = (heads + 2 * kv_heads) * width
        device = torch.device("cuda", torch.cuda.current_device())
        partials = torch.empty((4, size, columns), device=device, dtype=torch.float32)
        partials[0].fill_(2**24)
        partials[1].fill_(1)
        partials[2].fill_(-(2**24))
        partials[3].copy_(torch.arange(columns, device=device) % 16 / 32)
        qkv = ((partials[0] + partials[2]) + (partials[1] + partials[3])).bfloat16()[
            None
        ]

        cos = qkv.new_full((size, width), 0.75)
        sin = qkv.new_full((size, width), 0.25)
        weight = qkv.new_ones(width)

        def prepare(projections, splits):
            query = qkv.new_empty((1, heads, size, width))
            key = qkv.new_empty((1, kv_heads, size, width))
            value = torch.empty_like(key)
            _prefill_qkv[(size, heads + kv_heads)](
                projections,
                cos,
                sin,
                weight,
                weight,
                query,
                key,
                value,
                size,
                size,
                width,
                heads,
                kv_heads,
                1e-5,
                1e-5,
                True,
                splits,
                num_warps=1,
            )
            return query, key, value

        for expected, actual in zip(prepare(qkv, 1), prepare(partials, 4)):
            assert torch.equal(expected, actual)

    def test_device_loop_stops_on_eos_and_resets_for_each_launch(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            pytest.skip("Requires a CUDA SM120 device")
        pytest.importorskip("triton")
        from qwen3_asr_runtime.translation_cuda import _capture
        from qwen3_asr_runtime.translation_cuda_loop import DeviceDecodeLoop

        if not DeviceDecodeLoop.available():
            pytest.skip("CUDA conditional decoder requires NVIDIA runtime compilation")
        device = torch.device("cuda", torch.cuda.current_device())
        position = torch.zeros(1, dtype=torch.long, device=device)
        token = torch.zeros_like(position)

        def step() -> None:
            position.add_(1)
            token.add_(1)

        graph = _capture(device, step, keep_graph=True)
        loop = DeviceDecodeLoop.create(graph, position, token)
        if loop is None:
            pytest.skip("CUDA driver does not support conditional graphs")

        position.fill_(4)
        assert loop.run(10, -1) == 10
        position.fill_(3)
        token.zero_()
        assert loop.run(10, 0) == 3
        assert loop.run(3, 1) == 3
        token.fill_(3)
        assert loop.run(10, 7) == 7
        del loop
        graph.replay()
        assert position.item() == 8

        copy_graph = _capture(device, lambda: token.copy_(position), keep_graph=True)
        assert DeviceDecodeLoop.create(copy_graph, position, token) is None
        position.fill_(12)
        copy_graph.replay()
        assert token.item() == 12

    def test_native_cuda_decoder_returns_generated_suffix(self) -> None:
        model = FakeModel()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            model=model,
            tokenizer=FakeTokenizer(),
        )
        decoder = mock.Mock()
        suffix = torch.tensor([[21, 22]])
        decoder.try_generate_greedy.return_value = suffix
        translator._cuda_decoder = decoder

        tokens = torch.tensor([[10, 11, 12]])
        mask = torch.ones_like(tokens, dtype=torch.bool)
        result = translator._generate(tokens, max_new_tokens=4, attention_mask=mask)

        assert torch.equal(result, suffix)
        assert model.input_ids is None
        assert decoder.try_generate_greedy.call_args.args[2] is mask

    def test_packed_weights_oom_releases_one_cache_level_per_retry(self) -> None:
        pytest.importorskip("triton")
        from qwen3_asr_runtime import translation_cuda

        decoder = translation_cuda.HunyuanCudaDecoder(object(), penalty=1.05)
        packed_head = object()
        packed_gates = (object(),)
        decoder._packed_head = packed_head
        decoder._packed_gates = packed_gates
        decoder._packed_projections = ((object(), object(), object()),)
        packed_graph = mock.Mock()
        packed_graph.generate.side_effect = torch.OutOfMemoryError("test allocation")
        decoder.graphs.update({512: packed_graph, 1024: object()})
        dense_graph = mock.Mock()
        tokens = torch.tensor([[10, 11]])
        suffix = torch.tensor([[21, 22]])
        dense_graph.generate.return_value = suffix

        with mock.patch.object(
            translation_cuda,
            "_DecodeGraph",
            side_effect=[packed_graph, packed_graph, dense_graph],
        ) as build_graph:
            assert decoder._generate(tokens, 4, 1, 512) is suffix
            assert decoder._generate(tokens, 4, 1, 512) is suffix

        assert build_graph.call_args_list == [
            mock.call(
                decoder.model,
                512,
                decoder.penalty,
                packed_head=packed_head,
                packed_gates=packed_gates,
                packed_projections=None,
            ),
            mock.call(
                decoder.model,
                512,
                decoder.penalty,
                packed_head=packed_head,
                packed_gates=None,
                packed_projections=None,
            ),
            mock.call(
                decoder.model,
                512,
                decoder.penalty,
                packed_head=None,
                packed_gates=None,
                packed_projections=None,
            ),
        ]
        assert decoder._packed_head is None
        assert decoder._packed_gates is None
        assert decoder._packed_projections is None
        assert decoder.graphs == {512: dense_graph}

    def test_cuda_graph_requests_use_fresh_fallback_caches(self) -> None:
        from transformers import StaticCache
        from transformers.models.hunyuan_v1_dense.configuration_hunyuan_v1_dense import (
            HunYuanDenseV1Config,
        )

        model = FakeModel()
        model.config = HunYuanDenseV1Config()
        translator = HYMTTranslator(
            "fake-model",
            device="cpu",
            w8a16=False,
            fused_rmsnorm=False,
            model=model,
            tokenizer=FakeTokenizer(),
        )
        translator.input_device = torch.device("cuda:0")
        translator._cuda_decoder = mock.Mock()
        translator._cuda_decoder.try_generate_greedy.return_value = None
        input_ids = torch.tensor([[10, 11]])
        input_ids.to = mock.Mock(return_value=input_ids)

        translator._generate(input_ids, max_new_tokens=4)
        first = model.generate_kwargs["past_key_values"]
        assert isinstance(first, StaticCache)
        assert first.get_max_cache_shape() == 5
        assert model.generate_kwargs["cache_implementation"] is None

        translator._generate(input_ids, max_new_tokens=1)
        second = model.generate_kwargs["past_key_values"]
        assert isinstance(second, StaticCache)
        assert second.get_max_cache_shape() == 2
        assert second is not first

    def test_static_sdpa_attention_masks_are_causal_4d_views(self) -> None:
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))

        masks = _build_static_sdpa_attention_masks(
            model=model,
            batch_size=1,
            max_length=4,
            cache_max_length=5,
            prompt_len=2,
            source_attention_mask=None,
            device=torch.device("cpu"),
        )

        assert masks is not None
        assert tuple(masks.shape) == (1, 1, 4, 5)
        assert masks[0, 0].tolist() == [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [True, True, True, False, False],
            [True, True, True, True, False],
        ]
        assert tuple(
            _attention_mask_for_step(masks, torch.empty(1, 4), 2, prefill=True).shape
        ) == (1, 1, 2, 5)
        assert tuple(
            _attention_mask_for_step(masks, torch.empty(1, 4), 3, prefill=False).shape
        ) == (1, 1, 1, 5)

    def test_static_sdpa_attention_masks_fall_back_for_padded_prompts(self) -> None:
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))

        masks = _build_static_sdpa_attention_masks(
            model=model,
            batch_size=1,
            max_length=4,
            cache_max_length=4,
            prompt_len=3,
            source_attention_mask=torch.tensor([[True, False, True]]),
            device=torch.device("cpu"),
        )

        assert masks is None

    def test_fast_stop_eos_ids_accepts_single_eos_and_max_length_only(self) -> None:
        criteria = [
            MaxLengthCriteria(max_length=12),
            EosTokenCriteria(eos_token_id=torch.tensor([7])),
        ]

        assert _fast_stop_eos_token_ids(criteria) == frozenset({7})

    def test_fast_stop_eos_ids_rejects_multi_eos_or_unknown_criteria(self) -> None:
        assert (
            _fast_stop_eos_token_ids(
                [EosTokenCriteria(eos_token_id=torch.tensor([7, 8]))]
            )
            is None
        )
        assert _fast_stop_eos_token_ids([SimpleNamespace()]) is None


class TestHYMTModelPath:
    def test_empty_model_revision_is_none(self) -> None:
        assert _normalize_model_revision("  ") is None

    def test_local_files_keeps_existing_path(self, tmp_path: Path) -> None:
        model_path = str(tmp_path)

        assert _resolve_model_path(model_path, local_files_only=True) == model_path

    def test_model_revision_is_rejected_for_existing_local_path(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(
            ValueError, match="model_revision only applies to Hugging Face model ids"
        ):
            _resolve_model_path(
                str(tmp_path), local_files_only=True, model_revision="abc123"
            )

    def test_local_files_resolves_model_id_to_snapshot(self) -> None:
        snapshot_path = Path("/cache/snapshot")
        with mock.patch(
            "huggingface_hub.snapshot_download", return_value=snapshot_path
        ) as download:
            assert _resolve_model_path("org/model", local_files_only=True) == str(
                snapshot_path
            )

        download.assert_called_once_with(
            repo_id="org/model", revision=None, local_files_only=True
        )

    def test_local_files_resolves_model_id_to_pinned_snapshot(self) -> None:
        snapshot_path = Path("/cache/snapshot")
        with mock.patch(
            "huggingface_hub.snapshot_download", return_value=snapshot_path
        ) as download:
            assert _resolve_model_path(
                "org/model", local_files_only=True, model_revision="abc123"
            ) == str(snapshot_path)

        download.assert_called_once_with(
            repo_id="org/model", revision="abc123", local_files_only=True
        )

    def test_extracts_commit_from_model_or_snapshot_path(self) -> None:
        assert (
            _model_commit_hash(
                SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))
            )
            == "abc123"
        )
        assert (
            _snapshot_commit_from_path("/cache/models--org--model/snapshots/def456")
            == "def456"
        )
