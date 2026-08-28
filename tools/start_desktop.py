#!/usr/bin/env python3
"""Start the Funyi backend and source-built desktop client as one session."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Protocol


REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_DIR = REPO_ROOT / "desktop"
HEALTH_URL = "http://127.0.0.1:8000/healthz"
_PROFILE_OPTIONS_READY_ERROR = (
    "A Funyi backend is already running, so explicit profile options cannot be applied. "
    "Stop that backend or start without --allow-cpu/--no-translation."
)
_PORT_OCCUPIED_ERROR = (
    "Port 8000 is already in use by a service that is not a ready Funyi backend."
)


class LauncherError(RuntimeError):
    """An actionable source-launcher failure."""


class ServiceState(Enum):
    AVAILABLE = "available"
    READY = "ready"
    OCCUPIED = "occupied"


class ManagedProcess(Protocol):
    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class CommandResult(Protocol):
    returncode: int
    stdout: str


_MACOS_BUILD_TOOLS_ERROR = (
    "Xcode Command Line Tools are unavailable. Run xcode-select --install."
)
_WINDOWS_BUILD_TOOLS_ERROR = (
    "Visual Studio Build Tools 2022 with Desktop development with C++ was not found."
)


def _find_vswhere(
    which: Callable[[str], str | None], environ: Mapping[str, str]
) -> str | None:
    if path := which("vswhere"):
        return path
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        if program_files := environ.get(variable):
            candidate = (
                Path(program_files)
                / "Microsoft Visual Studio"
                / "Installer"
                / "vswhere.exe"
            )
            if candidate.is_file():
                return str(candidate)
    return None


def _native_build_tools_error(
    *,
    platform_name: str,
    which: Callable[[str], str | None],
    environ: Mapping[str, str],
    run: Callable[..., CommandResult],
) -> str | None:
    if platform_name == "darwin":
        executable = which("xcode-select")
        arguments = ["-p"]
        error = _MACOS_BUILD_TOOLS_ERROR
    elif platform_name == "win32":
        executable = _find_vswhere(which, environ)
        arguments = [
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ]
        error = _WINDOWS_BUILD_TOOLS_ERROR
    else:
        return None

    if executable is None:
        return error
    try:
        result = run(
            [executable, *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return error
    return None if result.returncode == 0 and result.stdout.strip() else error


def prerequisite_errors(
    *,
    platform_name: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
    environ: Mapping[str, str] = os.environ,
    run: Callable[..., CommandResult] = subprocess.run,
) -> list[str]:
    errors: list[str] = []
    if platform_name not in {"darwin", "win32"}:
        errors.append("The native desktop client supports Windows and macOS only.")
    required_tools = (
        ("uv", "uv was not found. Install it from https://docs.astral.sh/uv/."),
        ("corepack", "Corepack was not found. Install Node.js with Corepack enabled."),
        (
            "cargo",
            "Cargo was not found. Install the Rust toolchain from https://rustup.rs/.",
        ),
    )
    errors.extend(message for tool, message in required_tools if which(tool) is None)
    native_error = _native_build_tools_error(
        platform_name=platform_name,
        which=which,
        environ=environ,
        run=run,
    )
    if native_error is not None:
        errors.append(native_error)
    return errors


def backend_command(
    repo_root: Path = REPO_ROOT,
    *,
    python_executable: str = sys.executable,
    allow_cpu: bool = False,
    no_translation: bool = False,
) -> list[str]:
    command = [python_executable, str(repo_root / "realtime_server.py")]
    if allow_cpu:
        command.append("--allow-cpu")
    if no_translation:
        command.append("--no-translation")
    return command


def backend_environment(
    *,
    platform_name: str = sys.platform,
    environ: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    result = dict(environ)
    if platform_name == "win32":
        result.setdefault("TORCHDYNAMO_DISABLE", "1")
        result.setdefault("TORCH_COMPILE_DISABLE", "1")
    return result


def probe_service(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    health_url: str = HEALTH_URL,
    timeout_sec: float = 0.5,
) -> ServiceState:
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            pass
    except ConnectionRefusedError:
        return ServiceState.AVAILABLE
    except OSError:
        return ServiceState.OCCUPIED

    try:
        with urllib.request.urlopen(health_url, timeout=timeout_sec) as response:
            payload = json.loads(response.read(4096))
            if (
                response.status == 200
                and isinstance(payload, dict)
                and payload.get("status") == "ok"
                and payload.get("service") == "funyi"
            ):
                return ServiceState.READY
    except (OSError, ValueError):
        pass
    return ServiceState.OCCUPIED


def _validate_service_state(state: ServiceState, *, reuse_ready: bool) -> None:
    if state is ServiceState.OCCUPIED:
        raise LauncherError(_PORT_OCCUPIED_ERROR)
    if state is ServiceState.READY and not reuse_ready:
        raise LauncherError(_PROFILE_OPTIONS_READY_ERROR)


def start_backend_if_needed(
    state: ServiceState,
    *,
    command: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    reuse_ready: bool = True,
    popen: Callable[..., ManagedProcess] = subprocess.Popen,
) -> ManagedProcess | None:
    _validate_service_state(state, reuse_ready=reuse_ready)
    if state is ServiceState.READY:
        return None
    return popen(list(command), cwd=cwd, env=dict(env))


def wait_for_backend(
    process: ManagedProcess,
    *,
    probe: Callable[[], ServiceState] = probe_service,
    timeout_sec: float,
    poll_interval_sec: float = 0.5,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    deadline = monotonic() + timeout_sec
    while True:
        if probe() is ServiceState.READY:
            return
        return_code = process.poll()
        if return_code is not None:
            raise LauncherError(
                f"Funyi backend exited before it became ready (exit code {return_code})."
            )
        if monotonic() >= deadline:
            raise LauncherError(
                f"Funyi backend did not become ready within {timeout_sec:g} seconds."
            )
        sleep(poll_interval_sec)


def stop_owned_process(
    process: ManagedProcess | None, *, timeout_sec: float = 10
) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout_sec)


def _install_desktop_dependencies(
    *, run: Callable[..., CommandResult] = subprocess.run
) -> None:
    print("Checking desktop dependencies...", flush=True)
    run(
        ["corepack", "pnpm", "install", "--frozen-lockfile"],
        cwd=DESKTOP_DIR,
        check=True,
    )


def _print_doctor(errors: Sequence[str], state: ServiceState) -> int:
    if errors:
        for error in errors:
            print(f"[fail] {error}")
    else:
        print("[ok] Supported desktop platform and source toolchain found.")

    if state is ServiceState.READY:
        print("[ok] A ready Funyi backend is already listening on 127.0.0.1:8000.")
    elif state is ServiceState.AVAILABLE:
        print("[ok] Port 8000 is available for the Funyi backend.")
    else:
        print("[fail] Port 8000 is occupied by another service.")

    return 1 if errors or state is ServiceState.OCCUPIED else 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the local Funyi backend and desktop client together."
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Check source prerequisites and port availability without starting Funyi.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Use the slower-than-realtime CPU fallback for the backend.",
    )
    parser.add_argument(
        "--no-translation",
        action="store_true",
        help="Start ASR and timestamps without loading HY-MT translation.",
    )
    parser.add_argument(
        "--startup-timeout-sec",
        type=float,
        default=1800,
        help="Maximum wait for model download/load/prewarm. Default: 1800.",
    )
    args = parser.parse_args(argv)
    if args.startup_timeout_sec <= 0:
        parser.error("--startup-timeout-sec must be positive")
    return args


def run(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    errors = prerequisite_errors()
    initial_state = probe_service()
    if args.doctor:
        return _print_doctor(errors, initial_state)
    if errors:
        raise LauncherError("\n".join(errors))
    reuse_ready = not (args.allow_cpu or args.no_translation)
    _validate_service_state(initial_state, reuse_ready=reuse_ready)

    _install_desktop_dependencies()
    current_state = probe_service()
    command = backend_command(
        allow_cpu=args.allow_cpu,
        no_translation=args.no_translation,
    )
    backend = start_backend_if_needed(
        current_state,
        command=command,
        cwd=REPO_ROOT,
        env=backend_environment(),
        reuse_ready=reuse_ready,
    )
    try:
        if backend is None:
            print("Reusing the ready Funyi backend on 127.0.0.1:8000.", flush=True)
        else:
            print(
                "Waiting for model download, loading, and prewarm; backend logs remain visible...",
                flush=True,
            )
            wait_for_backend(backend, timeout_sec=args.startup_timeout_sec)
            print("Funyi backend is ready.", flush=True)

        desktop = subprocess.run(
            ["corepack", "pnpm", "run", "dev"],
            cwd=DESKTOP_DIR,
            check=False,
        )
        return int(desktop.returncode)
    finally:
        stop_owned_process(backend)


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        return 130
    except (LauncherError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Funyi could not start: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
