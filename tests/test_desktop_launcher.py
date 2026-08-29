from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.start_desktop import (
    LauncherError,
    backend_command,
    backend_environment,
    is_funyi_ready,
    prerequisite_errors,
    start_backend_if_needed,
    stop_owned_process,
    wait_for_backend,
)


class FakeContext:
    def __init__(self, value: object = None) -> None:
        self.value = value

    def __enter__(self) -> object:
        return self.value

    def __exit__(self, *args: object) -> None:
        del args


class FakeResponse:
    status = 200

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def read(self, limit: int) -> bytes:
        assert limit == 4096
        return json.dumps(self.payload).encode()


class FakeProcess:
    def __init__(
        self,
        polls: list[int | None] | None = None,
        *,
        pid: int = 4321,
    ) -> None:
        self._polls = list(polls or [None])
        self.pid = pid
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls: list[float | None] = []

    def poll(self) -> int | None:
        if len(self._polls) > 1:
            return self._polls.pop(0)
        return self._polls[0]

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        return 0


def test_prerequisite_errors_are_actionable() -> None:
    paths = {"uv": "/bin/uv", "cargo": None, "corepack": None}

    errors = prerequisite_errors(
        platform_name="linux",
        which=lambda name: paths.get(name),
    )

    assert errors == [
        "The native desktop client supports Windows and macOS only.",
        "Corepack was not found. Install Node.js with Corepack enabled.",
        "Cargo was not found. Install the Rust toolchain from https://rustup.rs/.",
    ]


def test_desktop_dependency_install_is_delegated_to_frozen_pnpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.start_desktop as launcher

    calls: list[tuple[list[str], Path, bool]] = []
    corepack = "C:/Program Files/nodejs/corepack.CMD"
    monkeypatch.setattr(launcher, "DESKTOP_DIR", Path("/repo/desktop"))
    monkeypatch.setattr(
        launcher.shutil,
        "which",
        lambda name: corepack if name == "corepack" else None,
    )

    def run(command: list[str], *, cwd: Path, check: bool) -> None:
        calls.append((command, cwd, check))

    launcher._install_desktop_dependencies(run=run)

    assert calls == [
        (
            [corepack, "pnpm", "install", "--frozen-lockfile"],
            Path("/repo/desktop"),
            True,
        )
    ]


def test_prerequisite_errors_detect_missing_macos_build_tools() -> None:
    paths = {
        "uv": "/bin/uv",
        "cargo": "/bin/cargo",
        "corepack": "/bin/corepack",
        "xcode-select": "/usr/bin/xcode-select",
    }

    errors = prerequisite_errors(
        platform_name="darwin",
        which=lambda name: paths.get(name),
        run=lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=""),
    )

    assert errors == [
        "Xcode Command Line Tools are unavailable. Run xcode-select --install."
    ]


def test_prerequisite_errors_accept_available_macos_build_tools() -> None:
    paths = {
        "uv": "/bin/uv",
        "cargo": "/bin/cargo",
        "corepack": "/bin/corepack",
        "xcode-select": "/usr/bin/xcode-select",
    }

    errors = prerequisite_errors(
        platform_name="darwin",
        which=lambda name: paths.get(name),
        run=lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="/Library/Developer/CommandLineTools\n"
        ),
    )

    assert errors == []


def test_prerequisite_errors_find_windows_build_tools_via_vswhere(
    tmp_path: Path,
) -> None:
    program_files = tmp_path / "Program Files (x86)"
    vswhere = program_files / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vswhere.parent.mkdir(parents=True)
    vswhere.touch()
    paths = {
        "uv": "C:/bin/uv.exe",
        "cargo": "C:/bin/cargo.exe",
        "corepack": "C:/bin/corepack.cmd",
    }

    errors = prerequisite_errors(
        platform_name="win32",
        which=lambda name: paths.get(name),
        environ={"ProgramFiles(x86)": str(program_files)},
        run=lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="C:/Program Files/Microsoft Visual Studio/2022/BuildTools\n",
        ),
    )

    assert errors == []


def test_prerequisite_errors_detect_missing_windows_build_tools() -> None:
    paths = {
        "uv": "C:/bin/uv.exe",
        "cargo": "C:/bin/cargo.exe",
        "corepack": "C:/bin/corepack.cmd",
        "vswhere": "C:/bin/vswhere.exe",
    }

    errors = prerequisite_errors(
        platform_name="win32",
        which=lambda name: paths.get(name),
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=""),
    )

    assert errors == [
        "Visual Studio Build Tools 2022 with Desktop development with C++ "
        "was not found."
    ]


def test_backend_command_preserves_service_defaults_and_common_opt_ins(
    tmp_path: Path,
) -> None:
    assert backend_command(
        tmp_path,
        python_executable="/venv/bin/python",
        instance_id="launch-123",
        allow_cpu=True,
        no_translation=True,
    ) == [
        "/venv/bin/python",
        str(tmp_path / "realtime_server.py"),
        "--instance-id",
        "launch-123",
        "--allow-cpu",
        "--no-translation",
    ]


def test_windows_backend_environment_preserves_explicit_compile_settings() -> None:
    assert backend_environment(
        platform_name="win32",
        environ={"TORCHDYNAMO_DISABLE": "custom"},
    ) == {
        "TORCHDYNAMO_DISABLE": "custom",
        "TORCH_COMPILE_DISABLE": "1",
    }


def test_funyi_readiness_probe_only_accepts_the_funyi_health_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.start_desktop as launcher

    def denied(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise PermissionError("socket access denied")

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        denied,
    )
    assert not is_funyi_ready()

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda *args, **kwargs: FakeContext(
            FakeResponse(
                {
                    "status": "ok",
                    "service": "funyi",
                    "pid": 57876,
                    "instance_id": "launch-123",
                }
            )
        ),
    )
    assert is_funyi_ready()
    assert is_funyi_ready(expected_instance_id="launch-123")
    assert not is_funyi_ready(expected_instance_id="another-launch")

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda *args, **kwargs: FakeContext(FakeResponse({"status": "ok"})),
    )
    assert not is_funyi_ready()

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda *args, **kwargs: FakeContext(FakeResponse({"service": "other"})),
    )
    assert not is_funyi_ready()


def test_start_backend_reuses_a_healthy_service_without_ownership() -> None:
    called = False

    def popen(*args: object, **kwargs: object) -> FakeProcess:
        nonlocal called
        called = True
        return FakeProcess()

    process = start_backend_if_needed(
        True,
        command=["python", "realtime_server.py"],
        cwd=Path("/repo"),
        env={},
        popen=popen,
    )

    assert process is None
    assert not called


def test_start_backend_does_not_silently_ignore_explicit_profile_options() -> None:
    with pytest.raises(LauncherError, match="profile options cannot be applied"):
        start_backend_if_needed(
            True,
            command=["python", "realtime_server.py", "--no-translation"],
            cwd=Path("/repo"),
            env={},
            reuse_ready=False,
        )


def test_start_backend_attempts_launch_when_no_ready_funyi_is_detected() -> None:
    process = FakeProcess()

    started = start_backend_if_needed(
        False,
        command=["python", "realtime_server.py"],
        cwd=Path("/repo"),
        env={},
        popen=lambda *args, **kwargs: process,
    )

    assert started is process


def test_wait_for_backend_returns_after_health_becomes_ready() -> None:
    states = iter([False, True])
    now = [0.0]
    probed_instance_ids: list[str] = []

    def probe(expected_instance_id: str) -> bool:
        probed_instance_ids.append(expected_instance_id)
        return next(states)

    wait_for_backend(
        FakeProcess(pid=4321),
        instance_id="launch-123",
        probe=probe,
        timeout_sec=10,
        poll_interval_sec=0.5,
        monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )

    assert now[0] == 0.5
    assert probed_instance_ids == ["launch-123", "launch-123"]


def test_wait_for_backend_accepts_wrapped_python_process_for_same_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.start_desktop as launcher

    payloads = iter(
        [
            {
                "status": "ok",
                "service": "funyi",
                "pid": 57876,
                "instance_id": "another-launch",
            },
            {
                "status": "ok",
                "service": "funyi",
                "pid": 57876,
                "instance_id": "launch-123",
            },
        ]
    )
    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda *args, **kwargs: FakeContext(FakeResponse(next(payloads))),
    )
    now = [0.0]

    wait_for_backend(
        FakeProcess(pid=8344),
        instance_id="launch-123",
        timeout_sec=10,
        poll_interval_sec=0.5,
        monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )

    assert now[0] == 0.5


def test_wait_for_backend_reports_early_process_exit() -> None:
    def unexpected_probe(expected_instance_id: str) -> bool:
        raise AssertionError(f"probed exited launch {expected_instance_id}")

    with pytest.raises(LauncherError, match="exit code 7"):
        wait_for_backend(
            FakeProcess([7]),
            instance_id="launch-123",
            probe=unexpected_probe,
            timeout_sec=10,
            poll_interval_sec=0.5,
        )


def test_wait_for_backend_reports_timeout() -> None:
    now = [0.0]

    with pytest.raises(LauncherError, match="did not become ready within 1 seconds"):
        wait_for_backend(
            FakeProcess(),
            instance_id="launch-123",
            probe=lambda expected_instance_id: False,
            timeout_sec=1,
            poll_interval_sec=0.5,
            monotonic=lambda: now[0],
            sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
        )


def test_stop_owned_process_terminates_only_a_running_child() -> None:
    running = FakeProcess([None])
    finished = FakeProcess([0])

    stop_owned_process(running, timeout_sec=3)
    stop_owned_process(finished, timeout_sec=3)

    assert running.terminate_calls == 1
    assert running.wait_calls == [3]
    assert finished.terminate_calls == 0
    assert finished.wait_calls == []


def test_stop_owned_process_kills_a_child_that_ignores_termination() -> None:
    process = FakeProcess([None])

    def timeout_wait(timeout: float | None = None) -> int:
        process.wait_calls.append(timeout)
        if len(process.wait_calls) == 1:
            raise subprocess.TimeoutExpired("backend", timeout)
        return 0

    process.wait = timeout_wait  # type: ignore[method-assign]

    stop_owned_process(process, timeout_sec=2)

    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_calls == [2, 2]


def test_stop_owned_process_tolerates_a_child_exiting_before_terminate() -> None:
    process = FakeProcess([None, 0])

    def already_finished() -> None:
        raise ProcessLookupError("already exited")

    process.terminate = already_finished  # type: ignore[method-assign]

    stop_owned_process(process)

    assert process.wait_calls == []


def test_run_starts_waits_launches_and_stops_an_owned_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.start_desktop as launcher

    process = FakeProcess()
    states = iter([False, False])
    events: list[str] = []
    corepack = "C:/Program Files/nodejs/corepack.CMD"

    monkeypatch.setattr(launcher, "prerequisite_errors", lambda: [])
    monkeypatch.setattr(launcher, "is_funyi_ready", lambda: next(states))
    monkeypatch.setattr(launcher, "_new_instance_id", lambda: "launch-123")
    monkeypatch.setattr(
        launcher.shutil,
        "which",
        lambda name: corepack if name == "corepack" else None,
    )
    monkeypatch.setattr(
        launcher,
        "_install_desktop_dependencies",
        lambda: events.append("install"),
    )

    def start(
        ready: bool,
        *,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        reuse_ready: bool,
    ) -> FakeProcess:
        del cwd, env
        assert not ready
        assert command[2:4] == ["--instance-id", "launch-123"]
        assert command[-1] == "--no-translation"
        assert not reuse_ready
        events.append("start")
        return process

    monkeypatch.setattr(launcher, "start_backend_if_needed", start)
    monkeypatch.setattr(
        launcher,
        "wait_for_backend",
        lambda child, *, instance_id, timeout_sec: events.append(
            f"wait:{child is process}:{instance_id}:{timeout_sec:g}"
        ),
    )

    def run_desktop(command: list[str], *, cwd: Path, check: bool) -> object:
        assert command == [corepack, "pnpm", "run", "dev"]
        assert cwd == launcher.DESKTOP_DIR
        assert not check
        events.append("desktop")
        return SimpleNamespace(returncode=4)

    monkeypatch.setattr(launcher.subprocess, "run", run_desktop)
    monkeypatch.setattr(
        launcher,
        "stop_owned_process",
        lambda child: events.append(f"stop:{child is process}"),
    )

    result = launcher.run(["--no-translation", "--startup-timeout-sec", "12"])

    assert result == 4
    assert events == [
        "install",
        "start",
        "wait:True:launch-123:12",
        "desktop",
        "stop:True",
    ]


def test_doctor_defers_port_ownership_to_backend_startup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tools.start_desktop as launcher

    monkeypatch.setattr(launcher, "prerequisite_errors", lambda: [])
    monkeypatch.setattr(launcher, "is_funyi_ready", lambda: False)

    assert launcher.run(["--doctor"]) == 0
    assert (
        "Port ownership will be verified when the backend starts"
        in capsys.readouterr().out
    )


def test_main_reports_process_launch_errors_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tools.start_desktop as launcher

    def fail() -> int:
        raise OSError("permission denied")

    monkeypatch.setattr(launcher, "run", fail)

    assert launcher.main() == 2
    assert capsys.readouterr().err == "Funyi could not start: permission denied\n"


def test_platform_wrappers_enter_the_locked_environment_and_forward_arguments() -> None:
    root = Path(__file__).resolve().parents[1]
    bash = (root / "scripts" / "start_funyi.sh").read_text(encoding="utf-8")
    powershell = (root / "scripts" / "start_funyi.ps1").read_text(encoding="utf-8")

    assert 'exec uv run --frozen python tools/start_desktop.py "$@"' in bash
    assert (
        'uv run --no-project --python 3.12 python tools/start_desktop.py "$@"' in bash
    )
    assert '"tools/start_desktop.py"' in powershell
    assert '"--no-project"' in powershell
    assert "$uvArgs += $RemainingArgs" in powershell


def test_macos_wrapper_runs_from_repo_root_and_forwards_arguments(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name, body in {
        "uname": "#!/usr/bin/env bash\nprintf 'Darwin\\n'\n",
        "uv": "#!/usr/bin/env bash\nprintf 'cwd=%s\\n' \"$PWD\"\nprintf '<%s>\\n' \"$@\"\n",
        "corepack": "#!/usr/bin/env bash\nexit 0\n",
        "cargo": "#!/usr/bin/env bash\nexit 0\n",
    }.items():
        executable = fake_bin / name
        executable.write_text(body, encoding="utf-8")
        executable.chmod(0o755)

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["bash", root / "scripts" / "start_funyi.sh", "--no-translation"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        },
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        f"cwd={root}",
        "<run>",
        "<--frozen>",
        "<python>",
        "<tools/start_desktop.py>",
        "<--no-translation>",
    ]


def test_doctor_wrapper_skips_project_dependency_sync(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name, body in {
        "uname": "#!/usr/bin/env bash\nprintf 'Darwin\\n'\n",
        "uv": "#!/usr/bin/env bash\nprintf '<%s>\\n' \"$@\"\n",
    }.items():
        executable = fake_bin / name
        executable.write_text(body, encoding="utf-8")
        executable.chmod(0o755)

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["bash", root / "scripts" / "start_funyi.sh", "--doctor"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        },
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "<run>",
        "<--no-project>",
        "<--python>",
        "<3.12>",
        "<python>",
        "<tools/start_desktop.py>",
        "<--doctor>",
    ]
