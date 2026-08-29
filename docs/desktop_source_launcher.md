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
- Fail early with actionable prerequisite errors.
- Reuse a healthy Funyi backend; never stop a process the launcher did not start.
- Otherwise start the backend, which reserves port 8000 before model initialization.
- Accept startup readiness only from the child process owned by the launcher.
- Run frozen pnpm install before launch; pnpm decides whether anything changed.
- Build and embed `ui/dist` before the Cargo launch; do not depend on a loopback
  frontend server.
- Preserve backend defaults unless the user passes an explicit option.

## Verify

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --group test pytest -q tests/test_desktop_launcher.py
make desktop-check
```
