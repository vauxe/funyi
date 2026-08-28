# Desktop source launcher

The source launcher starts the local backend and Tauri client as one owned
session. It uses the existing `uv`, Corepack/pnpm, Cargo, and model caches; it
does not install a packaged application.

## Use

```bash
# macOS
./scripts/start_funyi.sh

# Windows PowerShell
.\scripts\start_funyi.ps1

# Check prerequisites without loading models
./scripts/start_funyi.sh --doctor
```

## Contract

- Support Windows and macOS source checkouts only.
- Fail early with an actionable prerequisite or port error.
- Reuse a healthy Funyi backend; never stop a process the launcher did not start.
- Run frozen pnpm install before launch; pnpm decides whether anything changed.
- Preserve backend defaults unless the user passes an explicit option.

## Verify

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --group test pytest -q tests/test_desktop_launcher.py
make desktop-check
```
