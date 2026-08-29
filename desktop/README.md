# Funyi Desktop

Tauri client for the local Funyi ASR service. It captures system audio or
microphone input, sends 16 kHz `pcm_s16le` frames to `/ws/asr`, and uses
`/api/transcriptions` for local file transcription.

## Support

- Windows: system output via WASAPI loopback; microphone via WASAPI input.
- macOS: system audio via ScreenCaptureKit; microphone requires macOS 15+.

## Run

Use the supervised source launcher from the repository root. It installs or
refreshes desktop packages when needed, waits for the backend to become ready,
starts the client, and cleans up only the backend process that it owns.

macOS:

```bash
./scripts/start_funyi.sh
```

Windows PowerShell:

```powershell
.\scripts\start_funyi.ps1
```

Run `./scripts/start_funyi.sh --doctor` on macOS or
`.\scripts\start_funyi.ps1 --doctor` on Windows to check prerequisites without
loading models. See `../README.md` for backend profile options.

To run the backend and desktop client separately, start the backend from the
repository root first and then run:

```powershell
cd desktop
corepack pnpm install --frozen-lockfile
corepack pnpm run dev
```

The `dev` script builds `ui/dist` and launches the debug application directly
through Cargo. The window loads embedded assets and does not require a separate
loopback frontend server.

Connect to:

```text
ws://127.0.0.1:8000/ws/asr
```

Only `ws://` loopback service URLs are accepted. File transcription derives the
matching `http://` loopback API URL.

## Notes

- Windows builds require Visual Studio Build Tools 2022 with the
  `Desktop development with C++` workload and a Windows 10/11 SDK.
- macOS capture may require Screen & System Audio Recording or Microphone
  permission.
- User preferences are stored in the webview's `localStorage`.
