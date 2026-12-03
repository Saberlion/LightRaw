# build-cann-probe.ps1 — cross-compile cann_probe.c for OHOS devices
#
# The probe links NOTHING but libc: all vendor symbols (HIAI_MR_* / HIAI_HCL_*)
# are dlopen/dlsym'd at runtime, exactly like the app's om module
# (src-tauri/src/ohos_integration.rs), so no CANN import lib is needed here.
#
# Usage (repo root or anywhere):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cann-probe\build-cann-probe.ps1
#   powershell ... build-cann-probe.ps1 -Target x86_64     # DevEco emulator
param(
  [string]$Target = 'aarch64'   # aarch64 | x86_64
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
if (-not (Test-Path "$ndk\llvm\bin\clang.exe")) { throw "OHOS NDK clang not found at $ndk (junction broken?)" }
$triple = @{ aarch64 = 'aarch64-linux-ohos'; x86_64 = 'x86_64-linux-ohos' }[$Target]
if (-not $triple) { throw "unsupported -Target $Target" }
$out = Join-Path $here "cann_probe_$Target"
& "$ndk\llvm\bin\clang.exe" --target=$triple --sysroot="$ndk\sysroot" -O2 -Wall -o $out "$here\cann_probe.c"
if ($LASTEXITCODE -ne 0) { throw "clang failed" }
Write-Host "built: $out ($((Get-Item $out).Length) bytes)"
