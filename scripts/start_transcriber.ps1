# Use the checkout's Python and keep the console output visible.
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = $null
foreach ($environmentName in @('venv', '.venv')) {
    $candidate = Join-Path $projectRoot "$environmentName\Scripts\python.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        $pythonPath = $candidate
        break
    }
}

if ($null -eq $pythonPath) {
    [Console]::Error.WriteLine(
        "No project Python found in $projectRoot. See the README installation steps to set up venv or .venv."
    )
    exit 2
}

# The transcriber reads .env and resolves relative paths from its working directory.
Push-Location -LiteralPath $projectRoot -ErrorAction Stop
try {
    $PSNativeCommandUseErrorActionPreference = $false
    & $pythonPath -B -u (Join-Path $projectRoot 'transcriber.py') @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
