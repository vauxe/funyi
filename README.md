# Funyi

[中文](README.zh-CN.md)

Funyi is a local speech-to-text and live-caption tool powered by
`Qwen/Qwen3-ASR-1.7B`. It supports Windows/macOS desktop captions, file
transcription, timestamps, and optional HY-MT translation. Everything runs
locally for a single user.

## Demo

https://github.com/user-attachments/assets/cda710b8-5a05-4bd0-9e9f-5d2c9bc1de68

## Quick Start

From the repository root, run:

| Platform | Start Funyi | Check prerequisites only |
|---|---|---|
| macOS | `./scripts/start_funyi.sh` | `./scripts/start_funyi.sh --doctor` |
| Windows PowerShell | `.\scripts\start_funyi.ps1` | `.\scripts\start_funyi.ps1 --doctor` |

The launcher checks prerequisites, installs desktop dependencies, starts or
reuses the backend, and opens the desktop app. On exit, it stops only the
backend that it started.

- `--no-translation`: run ASR and timestamps only.
- `--allow-cpu`: use the CPU mode, which is slower than real time.

The first run downloads missing models. Later runs use the local cache.

## Requirements

- Python 3.11+ (`3.12` recommended) and `uv`.
- Backend: NVIDIA CUDA on Windows/Linux/WSL; Apple Silicon with macOS 14+; or
  the optional CPU mode.
- Desktop: Windows/macOS only, with Node.js and Corepack, Rust/Cargo, plus
  Visual Studio Build Tools 2022 (Windows) or Xcode Command Line Tools (macOS).
- Model download access, or local model directories.

## Run the Backend and Desktop Separately

To manage the two processes separately, open two terminals from the repository
root.

In the first terminal, start the backend:

```bash
./scripts/start_backend.sh
# PowerShell: .\scripts\start_backend.ps1
```

In the second terminal, start the desktop client:

```bash
cd desktop
corepack pnpm install --frozen-lockfile
corepack pnpm run dev
```

The desktop client connects to `ws://127.0.0.1:8000/ws/asr` by default. Check
that the backend is ready:

```bash
curl http://127.0.0.1:8000/healthz
```

Add `--help` to the backend start command to list all options. See
[`docs/realtime_asr_service.md`](docs/realtime_asr_service.md) for the
HTTP/WebSocket protocol and [`desktop/README.md`](desktop/README.md) for desktop
development.

## Models

| Role | Default | CLI flag |
|---|---|---|
| ASR | `Qwen/Qwen3-ASR-1.7B` | `--model` |
| Timestamps | `Qwen/Qwen3-ForcedAligner-0.6B` | `--timestamp-model` |
| Translation | `tencent/Hy-MT3-1.8B` | `--translation-model` |

Restart the backend after changing models. Apple Silicon MLX model IDs are in
[`docs/macos_mlx.md`](docs/macos_mlx.md).

## Development

```bash
uv run --group test pytest
git diff --check
```

- Desktop changes: run `make desktop-check`. Run `make help` for other commands.
- Model or runtime changes: follow
  [`docs/validation_and_regression.md`](docs/validation_and_regression.md).
- Keep private validation audio and reference results only in the git-ignored
  `local_data/` and `local_goldens/` directories. Never include them in a public
  release.

## Documentation

- [`desktop/README.md`](desktop/README.md): desktop development.
- [`docs/realtime_asr_service.md`](docs/realtime_asr_service.md): realtime and file-transcription APIs.
- [`docs/macos_mlx.md`](docs/macos_mlx.md) / [`docs/cpu_backend.md`](docs/cpu_backend.md): MLX and CPU backends.
- [`docs/performance_optimization.md`](docs/performance_optimization.md): performance optimization.
- [`docs/validation_and_regression.md`](docs/validation_and_regression.md): quality checks.

## License

Project code uses the MIT License. Some third-party files retain Apache-2.0
notices. See [`LICENSE`](LICENSE),
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt), and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
