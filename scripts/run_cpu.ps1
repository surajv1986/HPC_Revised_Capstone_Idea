param(
    [ValidateSet('pilot', 'core')]
    [string]$Mode = 'pilot',
    [string]$BuildDir = 'build-cmake',
    [string]$RunDir,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $candidatePaths = @(
        (Join-Path $projectRoot '.venv/Scripts/python.exe'),
        (Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
    )
    foreach ($candidate in $candidatePaths) {
        if (Test-Path -LiteralPath $candidate) { $Python = $candidate; break }
    }
    if (-not $Python) {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($pythonCommand -and $pythonCommand.Source -notlike '*WindowsApps*') {
            $Python = $pythonCommand.Source
        }
    }
}
if (-not $Python) { throw 'Pass -Python with the path to a Python installation containing NumPy and Matplotlib.' }

Push-Location $projectRoot
$oldPythonPath = $env:PYTHONPATH
try {
    $localPackages = Join-Path $projectRoot '.tools/python'
    if (Test-Path -LiteralPath $localPackages) {
        $env:PYTHONPATH = if ($oldPythonPath) { "$localPackages;$oldPythonPath" } else { $localPackages }
    }
    & $Python -c 'import numpy, matplotlib'
    if ($LASTEXITCODE -ne 0) { throw 'Install Python dependencies with: python -m pip install -r requirements.txt' }
    & (Join-Path $PSScriptRoot 'build_cpu.ps1') -BuildDir $BuildDir
    $binary = Join-Path $BuildDir 'matmul_bench.exe'
    if (-not (Test-Path -LiteralPath $binary)) { $binary = Join-Path $BuildDir 'Release/matmul_bench.exe' }
    if (-not (Test-Path -LiteralPath $binary)) { throw 'Compiled executable was not found.' }
    if (-not $RunDir) { $RunDir = Join-Path 'results' ("cpu-$Mode-" + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')) }
    if (Test-Path -LiteralPath $RunDir) { throw "Result path exists. Choose a new -RunDir to preserve earlier evidence: $RunDir" }
    New-Item -ItemType Directory -Path $RunDir | Out-Null
    & $Python -m unittest discover -s tests -p 'test_*.py' -v
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark tooling checks failed.' }
    & $Python scripts/validate.py --binary $binary --output-dir (Join-Path $RunDir 'validation')
    if ($LASTEXITCODE -ne 0) { throw 'Independent numerical validation failed.' }
    & $Python scripts/run_benchmarks.py --binary $binary --config "configs/$Mode.json" --output-dir (Join-Path $RunDir 'benchmark')
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark run failed. Inspect the run metadata and saved stderr.' }
    & $Python scripts/plot_results.py --input (Join-Path $RunDir 'benchmark/benchmark.csv')
    if ($LASTEXITCODE -ne 0) { throw 'Plot generation failed.' }
    Write-Output ("Completed CPU $Mode. Results: " + (Resolve-Path -LiteralPath $RunDir).Path)
} finally {
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}

