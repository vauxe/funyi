Param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $RemainingArgs
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")
Set-Location -LiteralPath $repoRoot

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Error "Required tool is missing: uv"
    exit 2
}

$doctor = $RemainingArgs -contains "--doctor"
if ($doctor) {
    $uvArgs = @(
        "run",
        "--no-project",
        "--python",
        "3.12",
        "python",
        "tools/start_desktop.py"
    )
} else {
    foreach ($tool in @("corepack", "cargo")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            Write-Error "Required tool is missing: $tool"
            exit 2
        }
    }
    $uvArgs = @(
        "run",
        "--frozen",
        "python",
        "tools/start_desktop.py"
    )
}

if ($RemainingArgs) {
    $uvArgs += $RemainingArgs
}

& uv @uvArgs
exit $LASTEXITCODE
