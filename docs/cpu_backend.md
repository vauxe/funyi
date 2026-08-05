# CPU Backend

The CPU backend runs the Torch/transformers path on ordinary CPU hardware. It is
an opt-in fallback for GPU-less Windows or Linux hosts and Intel (non-arm64)
Macs, where the MLX path is unavailable.

This profile runs slower than realtime. The ASR model, forced aligner, and HY-MT
translation all use fp32 on CPU, making it best suited to offline transcription
and smaller models.

## Enabling It

The Torch/transformers backends require CUDA by default. Opt into CPU with
`--allow-cpu`:

```bash
./scripts/start_backend.sh --allow-cpu
```

On native Windows:

```powershell
.\scripts\start_backend.ps1 --allow-cpu
```

`--allow-cpu` applies fp32 CPU placement to the ASR model, forced aligner, and
translation. With `--backend auto`, it also selects the transformers backend
instead of MLX on Apple Silicon. Per-component flags such as `--device-map`,
`--timestamp-device-map`, and `--translation-device` remain available for
explicit overrides.

An explicit `--backend mlx` choice takes precedence over `--allow-cpu`. Intel
Macs use the transformers path with `--allow-cpu`.

## What Runs On CPU

The CPU profile loads every model in fp32 because bf16/fp16 CPU kernels are
slow or unsupported. CUDA accelerators stay inactive:

- CUDA graph, FlashInfer, and the fused kernels are off.
- `--w8a16` and `--translation-w8a16` are ignored on CPU with a warning, because
  W8A16 is a CUDA Triton path.
- The forced-aligner `fused_rmsnorm` timestamp speedup is off; it is a
  CUDA-profile default.

FireRed Stream-VAD already runs on CPU via `onnxruntime`, unchanged.

## Recommended Configuration

CPU latency scales with model size, and the 1.7B ASR plus 1.8B translation are
heavy. For anything interactive, prefer the smaller ASR model and turn
translation off:

```bash
./scripts/start_backend.sh \
  --allow-cpu \
  --model Qwen/Qwen3-ASR-0.6B \
  --no-translation
```

For file transcription, choose `File` as the audio source in the desktop client;
it uses the same backend and tolerates slower-than-realtime decoding.

## Limitations

- Live streaming lags behind the audio, especially with the 1.7B ASR model or
  translation enabled.
- Per-token decode uses the unaccelerated fp32 path.

## Validation

The CPU path is held to the same quality posture as the CUDA and MLX backends:
CER vs the official-code golden and punctuation-stripped CER vs allowed SRT for
ASR, and chrF2 vs the stock-model golden for translation, never byte parity. The
public smoke (`compileall` and `pytest`) uses repository fixtures and covers CPU
device resolution and flag defaults. The CER / chrF2 sweep tools in
`@docs/validation_and_regression.md` currently target CUDA; running them against
the CPU device is a follow-up.
