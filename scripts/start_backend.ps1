Param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $RemainingArgs
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")
Set-Location -LiteralPath $repoRoot

# Windows TorchInductor/Triton needs a separate Triton toolchain. Disable
# automatic compile by default so HY-MT translation can start without it.
if (-not (Test-Path -LiteralPath "Env:TORCHDYNAMO_DISABLE")) {
    $env:TORCHDYNAMO_DISABLE = "1"
}
if (-not (Test-Path -LiteralPath "Env:TORCH_COMPILE_DISABLE")) {
    $env:TORCH_COMPILE_DISABLE = "1"
}

$uvArgs = @(
    "run",
    "--frozen",
    "python",
    "realtime_server.py"
)

if ($RemainingArgs) {
    $uvArgs += $RemainingArgs
}

& uv @uvArgs
exit $LASTEXITCODE
