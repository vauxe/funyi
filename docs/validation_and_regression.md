# Validation And Regression

Use this when changing correctness-sensitive runtime code, tools, service
behavior, or documented metrics. Public releases do not include private audio,
transcripts, or audio-derived outputs.

Local assets:

```bash
ASR_AUDIO=local_data/sample.wav
ASR_SRT=local_data/sample.srt
```

Keep validation audio in `local_data/` and generated outputs in
`local_goldens/`; both are ignored by git.

## Public Smoke

No private audio required:

```bash
uv run python -m compileall -q qwen3_asr_runtime realtime_server.py tools tests
uv run --group test pytest
git diff --check
```

## Exact Regression

Generate local goldens from audio you are allowed to use:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/generate_offline_regression_golden.py \
  --model Qwen/Qwen3-ASR-1.7B \
  --audio "$ASR_AUDIO" \
  --reference-srt "$ASR_SRT" \
  --output local_goldens/offline_regression.json

TRANSFORMERS_VERBOSITY=error uv run python tools/generate_streaming_regression_golden.py \
  --model Qwen/Qwen3-ASR-1.7B \
  --audio "$ASR_AUDIO" \
  --reference-srt "$ASR_SRT" \
  --output local_goldens/streaming_regression.json
```

Run default-path checks:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/run_regression.py \
  --golden local_goldens/offline_regression.json

TRANSFORMERS_VERBOSITY=error uv run python tools/run_streaming_regression.py \
  --golden local_goldens/streaming_regression.json

TRANSFORMERS_VERBOSITY=error uv run python tools/benchmark_streaming.py \
  --golden local_goldens/streaming_regression.json \
  --cases short_default_15s --step-ms 2000 --repeats 15 --check-final
```

Do not pass optimization flags to exact regression. CUDA graph, FlashInfer,
fused kernels, W8A16, and spec decode are CER-gated instead.

## CER Gates

Offline all-fused candidate:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/sweep_cer_vs_srt.py \
  --audio "$ASR_AUDIO" --srt "$ASR_SRT" \
  --paths base --window-sec 60 --num-windows 200 \
  --output local_goldens/cer/cer_base.json

TRANSFORMERS_VERBOSITY=error uv run python tools/sweep_cer_vs_srt.py \
  --audio "$ASR_AUDIO" --srt "$ASR_SRT" \
  --paths graph --window-sec 60 --num-windows 200 \
  --flashinfer --fused-rmsnorm --fused-linears \
  --output local_goldens/cer/cer_candidate.json

uv run python tools/merge_cer_sweeps.py \
  --input local_goldens/cer/cer_base.json=base \
          local_goldens/cer/cer_candidate.json=candidate \
  --output local_goldens/cer/cer_compare.json
```

Generic live30 streaming candidate:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/sweep_streaming_cer_vs_srt.py \
  --audio "$ASR_AUDIO" --srt "$ASR_SRT" \
  --paths graph --window-sec 60 --num-windows 167 --step-ms 1000 \
  --chunk-size-sec 2.0 --max-window-sec 30 --timed --spec-decode \
  --flashinfer --fused-rmsnorm --fused-linears \
  --output local_goldens/cer/streaming_cer_candidate.json
```

Low-latency library profile baseline. Keep CUDA graph prewarm enabled so the
candidate changes only the audio encoder graph:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/sweep_streaming_cer_vs_srt.py \
  --audio "$ASR_AUDIO" --srt "$ASR_SRT" \
  --paths graph --window-sec 60 --num-windows 167 --step-ms 500 \
  --chunk-size-sec 0.5 --unfixed-chunk-num 4 \
  --max-window-sec 20 --max-prefix-tokens 64 \
  --timed --spec-decode --cuda-graph-len-bucket 64 --prewarm-cuda-graph \
  --flashinfer --fused-rmsnorm --fused-linears \
  --output local_goldens/cer/streaming_cer_service_baseline.json
```

Run the candidate with the same cadence and fixed live shape, adding only
`--audio-cuda-graph`:

```bash
TRANSFORMERS_VERBOSITY=error uv run python tools/sweep_streaming_cer_vs_srt.py \
  --audio "$ASR_AUDIO" --srt "$ASR_SRT" \
  --paths graph --window-sec 60 --num-windows 167 --step-ms 500 \
  --chunk-size-sec 0.5 --unfixed-chunk-num 4 \
  --max-window-sec 20 --max-prefix-tokens 64 \
  --timed --spec-decode --cuda-graph-len-bucket 64 --prewarm-cuda-graph \
  --audio-cuda-graph \
  --flashinfer --fused-rmsnorm --fused-linears \
  --output local_goldens/cer/streaming_cer_service_candidate.json
```

Require identical final text hashes, CER, push counts, and model-decode update
counts before comparing wall and active-update latency. Both runs retain the
`500ms` push step and `0.5s` inference chunk.

Use `--strip-ruby` for SRT files with furigana annotations.

## WebSocket E2E

Use this when changing `realtime_server.py`, realtime session behavior,
WebSocket contracts, or service dependencies.

Before starting the host service, verify the previous run is gone:

```bash
ps -ef | grep -E 'realtime_server.py|ws_e2e_leak_check|pytest' | grep -v grep
ss -ltnp sport = :8000
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

This command is the ASR+timestamp-only service gate. It intentionally disables
translation so ASR, timestamp, throughput, and shutdown metrics stay comparable.
Use the launcher path so the same CLI defaults apply as in normal service startup.
The CUDA service default includes the fixed-shape audio encoder graph; pass
`--no-audio-cuda-graph` only for a same-command A/B baseline. This flag does not
change the 0.5s inference cadence.
Missing Hugging Face models are downloaded during startup. The default FireRed
VAD ONNX assets are vendored under `third_party/firered-stream-vad-onnx`; a
custom `--firered-vad-model-dir` must already exist locally.

```bash
./scripts/start_backend.sh --no-translation
```

Run a short fast sanity gate first. Continue to the long gate when CER, stable
segment count, repetition checks, and status counters all confirm intact stable
text.

```bash
uv run python tools/ws_e2e_leak_check.py \
  --url ws://127.0.0.1:8000/ws/asr \
  --audio "$ASR_AUDIO" \
  --reference-srt "$ASR_SRT" \
  --start-sec 0 \
  --max-audio-sec 60 \
  --chunk-sec 0.5 \
  --send-delay-sec 0.02 \
  --language Chinese \
  --finish-timeout-sec 240 \
  --no-event-timeout-sec 120 \
  --max-wall-sec 300 \
  --output-json /tmp/realtime-e2e-fast-60.json
```

Then run the long comparable gate:

```bash
uv run python tools/ws_e2e_leak_check.py \
  --url ws://127.0.0.1:8000/ws/asr \
  --audio "$ASR_AUDIO" \
  --reference-srt "$ASR_SRT" \
  --start-sec 0 \
  --max-audio-sec 600 \
  --chunk-sec 0.5 \
  --send-delay-sec 0.02 \
  --language Chinese \
  --finish-timeout-sec 900 \
  --no-event-timeout-sec 300 \
  --max-wall-sec 1500 \
  --output-json /tmp/realtime-e2e-fast-600.json
```

This is the fast service gate: audio is sent as quickly as the WebSocket allows,
while the server still decodes on its realtime cadence. Keep `--send-delay-sec`
consistent when comparing against prior fast results; a different send delay
changes the throughput envelope and is not a clean regression comparison.

For repetition fixes, also run a no-reference local debug audio through the same
command shape. Keep service timing, RSS, and whole-GPU telemetry out of
committed goldens.

After interruption or a failed E2E, repeat the process check above. A closed
client must not leave `realtime_server.py` doing CPU/GPU work, and port `8000`
must be released before the next comparable run.
