# coding=utf-8
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from qwen3_asr_runtime.model import Qwen3ASRModel
from qwen3_asr_runtime.spec_decode import spec_decode_generate


class FakeBackend:
    name = "fake"
    model = None
    processor = None
    device = None
    dtype = None

    def __init__(self) -> None:
        self.draft_calls: list[dict[str, object]] = []
        self.prompt_calls: list[str] = []

    def eval(self) -> None:
        return None

    def reset_decode_runtime(self) -> None:
        return None

    def apply_chat_template(
        self, messages, *, add_generation_prompt: bool, tokenize: bool
    ) -> str:
        del messages, add_generation_prompt, tokenize
        return "prompt:"

    def encode_text(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode_text(self, token_ids) -> str:
        return "".join("G" if int(tok) == 9001 else chr(int(tok)) for tok in token_ids)

    def infer_streaming_with_draft(
        self,
        prompt: str,
        wav: np.ndarray,
        draft_ids,
        *,
        max_new_tokens: int,
        stats=None,
    ) -> str:
        del wav, max_new_tokens
        self.draft_calls.append({"prompt": prompt, "draft_ids": list(draft_ids)})
        if stats is not None:
            stats["draft_tokens"] = len(list(draft_ids))
            stats["accepted_tokens"] = 1
        return "G"

    def infer_with_prompts(
        self,
        prompts: list[str],
        wavs: list[np.ndarray],
        *,
        max_inference_batch_size: int,
        max_new_tokens: int,
    ) -> list[str]:
        del wavs, max_inference_batch_size, max_new_tokens
        self.prompt_calls.extend(prompts)
        return ["F" for _ in prompts]


class TestStreamingSpecDraft:
    def test_low_latency_preset_uses_half_second_cadence(self) -> None:
        kwargs = Qwen3ASRModel.low_latency_preset_kwargs()

        assert kwargs["chunk_size_sec"] == 0.5
        assert kwargs["unfixed_chunk_num"] == 4
        assert kwargs["unfixed_token_num"] == 5
        assert kwargs["max_window_sec"] == 20.0
        assert kwargs["max_prefix_tokens"] == 64
        assert kwargs["spec_decode"]

    def test_trimmed_prefix_still_reuses_rollback_token_ids(self) -> None:
        backend = FakeBackend()
        model = Qwen3ASRModel(backend_runtime=backend, max_new_tokens=8)
        state = model.init_streaming_state(
            language="Chinese",
            unfixed_chunk_num=0,
            unfixed_token_num=2,
            chunk_size_sec=1.0,
            max_prefix_tokens=3,
            spec_decode=True,
        )
        state._raw_decoded = "abcdef"

        model._run_streaming_decode_step(state)

        assert len(backend.draft_calls) == 1
        assert backend.draft_calls[0]["prompt"] == state.prompt_raw + "bcd"
        assert backend.draft_calls[0]["draft_ids"] == [ord("e"), ord("f")]
        assert backend.prompt_calls == []
        assert state.carried_text_prefix == "a"
        assert state.committed_text == "a"
        assert state._raw_decoded == "bcdG"
        assert state.text == "abcdG"
        assert state.recognition_frame is not None
        assert state.recognition_frame.full_text == "abcdG"
        assert state.recognition_frame.generated_text == "G"
        assert state.spec_decode_stats["spec_attempt_steps"] == 1
        assert state.spec_decode_stats["spec_trimmed_attempt_steps"] == 1
        assert state.spec_decode_stats["spec_accepted_tokens"] == 1

    def test_initial_draft_is_verified_without_a_fixed_prefix(self) -> None:
        backend = FakeBackend()
        backend._early_draft_width = 3
        model = Qwen3ASRModel(backend_runtime=backend, max_new_tokens=8)
        state = model.init_streaming_state(language="Chinese", spec_decode=True)
        state._raw_decoded = "abcdef"
        state.chunk_id = 1

        model._run_streaming_decode_step(state)

        assert backend.draft_calls == [
            {"prompt": state.prompt_raw, "draft_ids": [ord("a"), ord("b"), ord("c")]}
        ]
        assert state.text == "G"

    def test_rolling_window_advances_audio_trim_cursor(self) -> None:
        backend = FakeBackend()
        model = Qwen3ASRModel(backend_runtime=backend, max_new_tokens=8)
        state = model.init_streaming_state(
            language="Chinese",
            chunk_size_sec=1.0,
            max_window_sec=1.0,
        )

        model.streaming_transcribe(np.ones(16_000, dtype=np.float32), state)
        model.streaming_transcribe(np.ones(16_000, dtype=np.float32), state)

        assert state.audio_seen_samples == 32000
        assert state.audio_trim_cursor == 16000
        assert state.audio_dropped_samples == 16000
        assert state.audio_accum.shape[0] == 16000
        assert state.recognition_frame is not None
        assert state.recognition_frame.window_start_sample == 16000
        assert state.recognition_frame.audio_end_sample == 32000


class FakeSpecThinker:
    generation_config = SimpleNamespace(eos_token_id=[])
    config = SimpleNamespace(eos_token_id=[])

    def __init__(self, preds: list[int]) -> None:
        self.preds = preds
        self.rope_deltas = None

    def __call__(self, *args, **kwargs):
        del args
        keep = int(kwargs["logits_to_keep"])
        vocab = max(self.preds[:keep]) + 1
        logits = torch.full((1, keep, vocab), -1000.0)
        for idx, tok in enumerate(self.preds[:keep]):
            logits[0, idx, tok] = 0.0
        return SimpleNamespace(logits=logits)


class TestSpecDecodeBudget:
    def test_draft_is_clipped_to_max_new_tokens_before_acceptance(self) -> None:
        thinker = FakeSpecThinker(preds=[3, 4, 99])
        out = spec_decode_generate(
            thinker,
            input_ids=torch.tensor([[1, 2]], dtype=torch.long),
            input_features=None,
            attention_mask=torch.ones((1, 2), dtype=torch.long),
            feature_attention_mask=None,
            draft_ids=[3, 4, 5],
            max_new_tokens=2,
        )

        assert out.tolist() == [[1, 2, 3, 4]]
