# macOS MLX Backend

The MLX backend is the Apple Silicon macOS path. It runs the ASR model, the
forced aligner, and HY-MT translation on Metal through local model layers in
this repository. Model selection belongs to the local WebSocket service; the
desktop client connects to that service.

The locked Python environment targets macOS 14+ on Apple Silicon. In particular,
the FireRed VAD dependency set resolves `onnxruntime` from macOS 14 arm64 wheels.

On Apple Silicon, `--backend auto` resolves to MLX when `mlx` is installed.
`--allow-cpu` switches the automatic choice to the transformers CPU fallback.
Use `--backend mlx` to force MLX even when `--allow-cpu` is present.

## Supported Models

Supported here means the repository has a dedicated MLX model layer for the
checkpoint family and the service can route it through the macOS backend. Public
release quality is still gated locally by the same goldens as the CUDA path.

| Role | Model ID | CLI flag | Notes |
|---|---|---|---|
| ASR | `Qwen/Qwen3-ASR-0.6B` | `--model` | Official checkpoint. |
| ASR | `Qwen/Qwen3-ASR-1.7B` | `--model` | Default ASR model. |
| ASR | `mlx-community/Qwen3-ASR-0.6B-4bit` | `--model` | Lower-memory 4-bit checkpoint. |
| ASR | `mlx-community/Qwen3-ASR-1.7B-4bit` | `--model` | Lower-memory 1.7B checkpoint. |
| Forced aligner | `Qwen/Qwen3-ForcedAligner-0.6B` | `--timestamp-model` | Default timestamp model. |
| Forced aligner | `mlx-community/Qwen3-ForcedAligner-0.6B-4bit` | `--timestamp-model` | Lower-memory timestamp model. |
| Translation | `tencent/Hy-MT2-1.8B` | `--translation-model` | Default translation model. |
| Translation | `mlx-community/Hy-MT2-1.8B-4bit` | `--translation-model` | Lower-memory translation model. |

The Qwen ASR checkpoints share `qwen3_asr_runtime/mlx_qwen3_asr/` plus
`qwen3_asr_runtime/mlx_common/`. The forced aligner reuses that Qwen ASR model
layer but has a timestamp classifier head, so it is not an ASR model. HY-MT
translation uses `qwen3_asr_runtime/mlx_hunyuan/`; it shares only the common MLX
primitives.

Other MLX conversions with the same config shape may also load through these CLI
flags. Treat them as supported after they pass the local golden gates.

## Switching Models

Model switching requires a backend restart. The desktop client then reconnects
to the same WebSocket URL.

Switch models with the role-specific CLI flags. For a lower-memory Apple Silicon
run:

```bash
./scripts/start_backend.sh \
  --model mlx-community/Qwen3-ASR-0.6B-4bit \
  --timestamp-model mlx-community/Qwen3-ForcedAligner-0.6B-4bit \
  --translation-model mlx-community/Hy-MT2-1.8B-4bit
```

Use `--model mlx-community/Qwen3-ASR-1.7B-4bit` for the 1.7B 4-bit ASR variant.
To keep the default models, run:

```bash
./scripts/start_backend.sh
```

Run the ASR-and-timestamps profile:

```bash
./scripts/start_backend.sh --no-translation
```

`auto` chooses MLX on Apple Silicon. To force it explicitly:

```bash
./scripts/start_backend.sh --backend mlx
```

Use local model directories instead of Hugging Face ids:

```bash
./scripts/start_backend.sh \
  --model /path/to/Qwen3-ASR-1.7B \
  --timestamp-model /path/to/Qwen3-ForcedAligner-0.6B \
  --translation-model /path/to/Hy-MT2-1.8B
```

Missing Hugging Face models are downloaded during startup and reused from the
local cache on later runs.
