# build-asan-ohos.ps1 — Build liblightraw.so with AddressSanitizer for OHOS (aarch64)
#
# Instruments ALL Rust code (including rebuilt std) with ASAN memory checks.
# The resulting .so detects: NULL deref, use-after-free, buffer overflow,
# double-free, stack overflow — BEFORE the data reaches the Maleoon driver.
#
# Usage:
#   powershell -File scripts\build-asan-ohos.ps1          # check only (fast)
#   powershell -File scripts\build-asan-ohos.ps1 -Build   # full build (.so)
#
# Requirements:
#   - nightly Rust: rustup toolchain install nightly
#   - rust-src: rustup component add rust-src --toolchain nightly
#   - OHOS NDK at ~\ohos-devstudio\sdk\default\openharmony\native
#
# Deploying to device (after -Build):
#   1. Copy target/aarch64-unknown-linux-ohos/debug/liblightraw.so to the HAP
#   2. Copy $ndk/llvm/lib/clang/15.0.4/lib/aarch64-linux-ohos/libclang_rt.asan.so
#      to the HAP libs/arm64-v8a/
#   3. Install the HAP; ASAN errors will appear in hilog + app.log
#
param(
  [switch]$Build,
  [switch]$Release
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$dev = "$env:LOCALAPPDATA\Programs\DevEco Studio"

# ---------- 1. verify prerequisites ----------
$rustup = "$env:USERPROFILE\.cargo\bin\rustup.exe"
if (-not (Test-Path $rustup)) { $rustup = "rustup" }  # fallback to PATH

foreach ($p in @(
  "$ndk\llvm\bin\clang.exe",
  "$ndk\llvm\lib\clang\15.0.4\lib\aarch64-linux-ohos\libclang_rt.asan.so",
  "$dev\sdk\default\openharmony\native\build-tools\cmake\bin\cmake.exe",
  "$dev\sdk\default\openharmony\native\build-tools\cmake\bin\ninja.exe"
)) {
  if (-not (Test-Path $p)) { Write-Host "MISSING: $p" -ForegroundColor Red; exit 1 }
}
$toolchains = & $rustup toolchain list 2>&1 | Out-String
if ($toolchains -notmatch 'nightly') {
  Write-Host 'MISSING: nightly Rust. Run: rustup toolchain install nightly' -ForegroundColor Red
  exit 1
}
$nightlyVer = & $rustup run nightly rustc --version 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
  Write-Host "MISSING: nightly Rust broken. $nightlyVer" -ForegroundColor Red
  exit 1
}
Write-Host "nightly: $($nightlyVer.Trim())" -ForegroundColor Cyan
Write-Host 'prerequisites OK' -ForegroundColor Green

# ---------- 2. environment ----------
# NDK's cmake/ninja — required for C dependencies (aws-lc-sys, ring, ORT)
$ndkCMake = "$dev\sdk\default\openharmony\native\build-tools\cmake\bin"
$env:Path = "$ndkCMake;$env:Path"

# Cross-compilation env (same as build-ohos.ps1)
$env:OHOS_HOME = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony"
$env:OHOS_NDK_HOME = "$env:OHOS_HOME\native"
$env:DEVECO_SDK_HOME = "$env:USERPROFILE\ohos-devstudio\sdk"
$env:CMAKE_TOOLCHAIN_FILE = "$repo\src-tauri\ohos\ohos-toolchain.cmake"
$env:CMAKE_GENERATOR = 'Ninja'
$env:ORT_SKIP_DOWNLOAD = '1'
$env:ORT_DYLIB_PATH = 'libonnxruntime.so'
$env:OHOS_ARCH = 'aarch64'
$_t = 'aarch64_unknown_linux_ohos'
Set-Item "Env:CC_$_t"  "$env:USERPROFILE\.cargo\bin\aarch64-unknown-linux-ohos-clang.cmd"
Set-Item "Env:CXX_$_t" "$env:USERPROFILE\.cargo\bin\aarch64-unknown-linux-ohos-clang++.cmd"
Set-Item "Env:AR_$_t"  "$env:USERPROFILE\.cargo\bin\aarch64-unknown-linux-ohos-ar.cmd"

# ---------- 3. ASAN flags ----------
# -Z sanitizer=address: instrument Rust code with ASAN checks
# -Z external-clangrt: skip Rust's built-in ASAN runtime, use NDK's instead
# -C link-arg=-fsanitize=address: tell the linker to link ASAN
# -C link-arg=-L...: point to the NDK's ASAN runtime library
$asanLib = "$ndk\llvm\lib\clang\15.0.4\lib\aarch64-linux-ohos"
$env:RUSTFLAGS = "-Z sanitizer=address -Z external-clangrt -C link-arg=-fsanitize=address -C link-arg=-L$asanLib"

Write-Host "RUSTFLAGS: $env:RUSTFLAGS" -ForegroundColor Cyan
Write-Host "PATH cmake: $((Get-Command cmake).Source)" -ForegroundColor Cyan
Write-Host "PATH ninja: $((Get-Command ninja).Source)" -ForegroundColor Cyan

# ---------- 4. build ----------
Push-Location "$repo\src-tauri"
try {
  $profile = if ($Release) { 'release' } else { 'debug' }
  $args = @('+nightly', 'check', '--target', 'aarch64-unknown-linux-ohos', '--lib', '-Z', 'build-std=core,std')
  if ($Build) {
    $args = @('+nightly', 'build', '--target', 'aarch64-unknown-linux-ohos', '--lib', '-Z', 'build-std=core,std')
    if ($Release) { $args += '--release' }
  }

  Write-Host "`nRunning: cargo $($args -join ' ')" -ForegroundColor Cyan
  $start = Get-Date
  # Set RUSTUP_TOOLCHAIN so cargo uses nightly (the +nightly prefix doesn't work with direct cargo.exe)
  $env:RUSTUP_TOOLCHAIN = 'nightly'
  $cargoExe = "$env:USERPROFILE\.cargo\bin\cargo.exe"
  $args = $args | Where-Object { $_ -ne '+nightly' }  # remove +nightly, we use env var

  # Run cargo without PowerShell's stderr-as-error interference
  # (use cmd.exe wrapper to avoid PowerShell NativeCommandError on stderr)
  $cmdLine = "`"$cargoExe`" $($args -join ' ') 2>&1"
  $output = cmd /c $cmdLine 2>$null | Out-String
  $exitCode = $LASTEXITCODE
  $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds)

  if ($exitCode -eq 0) {
    Write-Host "ASAN build PASSED (${elapsed}s)" -ForegroundColor Green
    if ($Build) {
      $so = "target\aarch64-unknown-linux-ohos\$profile\liblightraw.so"
      $size = [math]::Round((Get-Item $so).Length / 1MB, 1)
      Write-Host "  output: $so ($size MB)" -ForegroundColor Green
      Write-Host "`nDeploy to device:" -ForegroundColor Cyan
      Write-Host "  1. Replace liblightraw.so in the HAP"
      Write-Host "  2. Add libclang_rt.asan.so ($asanLib) to HAP libs/arm64-v8a/"
      Write-Host "  3. Set ASAN_OPTIONS=handle_segv=0 (let the system handle SIGSEGV for faultlog)"
    }
  } else {
    Write-Host "ASAN build FAILED (exit $exitCode, ${elapsed}s)" -ForegroundColor Red
    # Show last 20 lines of output for debugging
    $output -split "`n" | Select-Object -Last 20 | ForEach-Object { Write-Host "  $_" }
  }
  exit $exitCode
} finally {
  Pop-Location
  # Clean up so subsequent builds are unaffected
  Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
  Remove-Item Env:RUSTUP_TOOLCHAIN -ErrorAction SilentlyContinue
}
