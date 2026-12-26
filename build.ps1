# Build, test, train and record.
#   ./build.ps1                everything (needs your SMB1 dump, Mesen 2 and a C compiler)
#   ./build.ps1 -NoCapture     build and test only; tests that need the ROM are skipped without one
#   ./build.ps1 -Play          build, then watch the agent learn live in Mesen's window
param(
    [string]$Rom,
    [string]$Mesen,
    [switch]$FetchMesen,
    [switch]$NoCapture,
    [switch]$Play
)
$ErrorActionPreference = 'Stop'
if ($Rom) { $env:SMB1_ROM = (Resolve-Path $Rom).Path }
$emuArgs = @(); if ($Mesen) { $emuArgs += '--mesen', (Resolve-Path $Mesen).Path }
if ($FetchMesen) { $emuArgs += '--fetch-mesen' }
Set-Location $PSScriptRoot

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    Write-Host "`n== $Name" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE) { Write-Host "FAILED: $Name" -ForegroundColor Red; exit 1 }
}

Invoke-Step 'Assemble the agent, the boot code and the loader' @('tools/asm6502.py', '--crosscheck')
Invoke-Step 'Encode the movie' @('tools/encode_ace_inputs.py')
if ($Play) {
    Invoke-Step 'Play' (@('tools/run_training_and_capture.py', '--play') + $emuArgs)
    exit 0
}
Invoke-Step 'Test the 6502 code (a few minutes)' @('tests/test_rl_6502.py')
if ($NoCapture) { Write-Host "`nBuilt and tested." -ForegroundColor Green; exit 0 }
Invoke-Step 'Trace SMB1 for free RAM and collisions (two minutes)' @('tools/find_safe_ram.py')
Invoke-Step 'Train in Mesen and record it (about half an hour)' (@('tools/run_training_and_capture.py') + $emuArgs)
Write-Host "`nAll steps passed." -ForegroundColor Green
