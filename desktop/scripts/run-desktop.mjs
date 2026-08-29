import { spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import "./build-ui.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const environment = { ...process.env };

// Tauri uses this internal build variable to replace frontendDist with a dev URL.
// Never let a stale parent value turn the embedded source UI back into an HTTP page.
delete environment.TAURI_CONFIG;

const cargo = spawn("cargo", ["run", "--manifest-path", join(root, "src-tauri", "Cargo.toml")], {
  cwd: root,
  env: environment,
  stdio: "inherit",
});

cargo.once("error", (error) => {
  console.error(`Could not start Cargo: ${error.message}`);
  process.exitCode = 1;
});

cargo.once("exit", (code) => {
  process.exitCode = code ?? 1;
});
