# Funyi

[English](README.md)

Funyi 是基于 `Qwen/Qwen3-ASR-1.7B` 的本地语音转文字和实时字幕工具，支持
Windows/macOS 桌面字幕、本地文件转写、时间戳和可选的 HY-MT 翻译。
所有服务在本机运行，面向单用户使用。

## 演示

https://github.com/user-attachments/assets/cda710b8-5a05-4bd0-9e9f-5d2c9bc1de68

## 快速开始

在仓库根目录执行：

| 平台 | 启动 Funyi | 仅检查环境 |
|---|---|---|
| macOS | `./scripts/start_funyi.sh` | `./scripts/start_funyi.sh --doctor` |
| Windows PowerShell | `.\scripts\start_funyi.ps1` | `.\scripts\start_funyi.ps1 --doctor` |

启动器会自动检查环境、安装桌面依赖、启动或复用后端，并打开桌面端。退出后，
它只停止自己启动的后端。

- `--no-translation`：只启用 ASR 和时间戳。
- `--allow-cpu`：使用 CPU 后备模式，速度低于实时。

首次启动会下载缺失的模型，之后复用本地缓存。

## 环境要求

- Python 3.11+（推荐 `3.12`）和 `uv`。
- 后端：Windows/Linux/WSL 需要 NVIDIA CUDA；macOS 需要 Apple Silicon 和
  macOS 14+；也可显式启用 CPU 后备模式。
- 桌面端仅支持 Windows/macOS，需要 Node.js 与 Corepack、Rust/Cargo，以及
  Visual Studio Build Tools 2022（Windows）或 Xcode Command Line Tools（macOS）。
- 能下载模型，或已经准备好本地模型目录。

## 分别启动后端和桌面端

需要分别管理两个进程时，在仓库根目录打开两个终端。

终端一，启动后端：

```bash
./scripts/start_backend.sh
# PowerShell：.\scripts\start_backend.ps1
```

终端二，启动桌面端：

```bash
cd desktop
corepack pnpm install --frozen-lockfile
corepack pnpm run dev
```

桌面端默认连接 `ws://127.0.0.1:8000/ws/asr`。检查后端是否就绪：

```bash
curl http://127.0.0.1:8000/healthz
```

在后端启动命令后加 `--help` 查看全部参数。HTTP/WebSocket 协议见
[`docs/realtime_asr_service.md`](docs/realtime_asr_service.md)；桌面端开发说明见
[`desktop/README.md`](desktop/README.md)。

## 模型

| 角色 | 默认模型 | CLI 参数 |
|---|---|---|
| ASR | `Qwen/Qwen3-ASR-1.7B` | `--model` |
| 时间戳 | `Qwen/Qwen3-ForcedAligner-0.6B` | `--timestamp-model` |
| 翻译 | `tencent/Hy-MT2-1.8B` | `--translation-model` |

修改模型后需要重启后端。Apple Silicon MLX 模型 ID 见
[`docs/macos_mlx.md`](docs/macos_mlx.md)。

## 开发

```bash
uv run --group test pytest
git diff --check
```

- 修改桌面端：运行 `make desktop-check`。`make help` 可查看其他命令。
- 修改模型或运行时：按
  [`docs/validation_and_regression.md`](docs/validation_and_regression.md) 完成质量检查。
- 私有验证音频和基准结果只能放在 Git 忽略的 `local_data/` 和
  `local_goldens/` 中，不得包含在公开发布中。

## 文档

- [`desktop/README.md`](desktop/README.md)：桌面端开发。
- [`docs/realtime_asr_service.md`](docs/realtime_asr_service.md)：实时与文件转写 API。
- [`docs/macos_mlx.md`](docs/macos_mlx.md) / [`docs/cpu_backend.md`](docs/cpu_backend.md)：MLX 和 CPU 后端。
- [`docs/performance_optimization.md`](docs/performance_optimization.md)：性能优化。
- [`docs/validation_and_regression.md`](docs/validation_and_regression.md)：质量检查。

## 许可证

项目代码采用 MIT 许可证。部分第三方文件保留 Apache-2.0 声明。详见
[`LICENSE`](LICENSE)、[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) 和
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
