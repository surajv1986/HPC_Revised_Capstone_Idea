param(
    [string]$BuildDir = 'build',
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$localCmake = Join-Path $projectRoot '.tools/python/cmake/data/bin/cmake.exe'
if (Test-Path -LiteralPath $localCmake) {
    $cmakeExe = $localCmake
} else {
    $cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
    if (-not $cmakeCommand) { throw 'CMake is missing. Install CMake and reopen PowerShell, then rerun this script.' }
    $cmakeExe = $cmakeCommand.Source
}
$ctestExe = Join-Path (Split-Path -Parent $cmakeExe) 'ctest.exe'
$compiler = Get-Command g++ -ErrorAction SilentlyContinue
$makeCommand = Get-Command mingw32-make -ErrorAction SilentlyContinue

Push-Location $projectRoot
try {
    if ($compiler -and $makeCommand) {
        & $cmakeExe -S . -B $BuildDir -G 'MinGW Makefiles' '-DCMAKE_BUILD_TYPE=Release' '-DMATMUL_ENABLE_CUDA=OFF' "-DCMAKE_CXX_COMPILER=$($compiler.Source)" "-DCMAKE_MAKE_PROGRAM=$($makeCommand.Source)"
    } else {
        # For MSVC, run from a Developer PowerShell with C++ tools installed.
        & $cmakeExe -S . -B $BuildDir '-DCMAKE_BUILD_TYPE=Release' '-DMATMUL_ENABLE_CUDA=OFF'
    }
    if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed ($LASTEXITCODE)" }
    & $cmakeExe --build $BuildDir --config Release --parallel 4
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed ($LASTEXITCODE)" }
    if (-not $SkipTests) {
        & $ctestExe --test-dir $BuildDir -C Release --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw "Correctness tests failed ($LASTEXITCODE)" }
    }
} finally {
    Pop-Location
}

