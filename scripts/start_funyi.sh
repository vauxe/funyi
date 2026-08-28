#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != "Darwin" ]]; then
    printf '%s\n' 'Funyi native desktop supports macOS and Windows only.' >&2
    printf '%s\n' 'On Windows, run .\scripts\start_funyi.ps1 in PowerShell.' >&2
    exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' 'Required tool is missing: uv' >&2
    exit 2
fi

doctor=false
for arg in "$@"; do
    if [[ "$arg" == "--doctor" ]]; then
        doctor=true
        break
    fi
done

if [[ "$doctor" == true ]]; then
    exec uv run --no-project --python 3.12 python tools/start_desktop.py "$@"
fi

for tool in corepack cargo; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool is missing: %s\n' "$tool" >&2
        exit 2
    fi
done

exec uv run --frozen python tools/start_desktop.py "$@"
