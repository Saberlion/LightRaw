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
#   - pinned ASAN nightly (2026-11-28 bits): the -Z sanitizer/-Z build-std
#     flags are nightly-only, so the diagnostic toolchain is PINNED to a
#     dated version for reproducibility. Everything else (regular builds,
#     releases) stays on the 1.98 release toolchain. Setup:
#       rustup toolchain install nightly-2026-11-28
#       rustup toolchain link asan-nightly-2026-11-28 %USERPROFILE%\.rustup\toolchains\nightly-x86_64-pc-windows-msvc
#   - rust-src: rustup component add rust-src --toolchain nightly
#   - OHOS NDK at ~\ohos-devstudio\sdk\default\openharmony\native
#
# Deploying to device (after -Build):
#   1. Copy target-asan/aarch64-unknown-linux-ohos/debug/liblightraw.so to the HAP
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
# Pinned diagnostic toolchain (2026-11-28 bits). The -Z flags below are
# nightly-only; a dated pin keeps ASAN runs reproducible and immune to
# `rustup update nightly` drift.
$asanToolchain = 'asan-nightly-2026-11-28'
$toolchains = & $rustup toolchain list 2>&1 | Out-String
if ($toolchains -notmatch [regex]::Escape($asanToolchain)) {
  Write-Host "MISSING: pinned ASAN nightly '$asanToolchain' (see header for setup)" -ForegroundColor Red
  exit 1
}
$nightlyVer = & $rustup run $asanToolchain rustc --version 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
  Write-Host "MISSING: pinned ASAN nightly broken. $nightlyVer" -ForegroundColor Red
  exit 1
}
Write-Host "ASAN toolchain: $($nightlyVer.Trim())  [$asanToolchain]" -ForegroundColor Cyan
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

# Dedicated target dir (2026-11-30): the ASAN RUSTFLAGS give every unit a
# different fingerprint from the regular build, so sharing `target/` buys
# nothing in cache reuse but DOES cause cargo build-dir lock contention —
# a concurrent build-ohos.ps1 run stalls behind this one (or vice versa)
# with near-zero CPU while the lock holder compiles. Cost: one cold rebuild
# of the instrumented tree in the new dir; after that the ASAN cache is
# stable and both pipelines can run in parallel.
$env:CARGO_TARGET_DIR = "$repo\src-tauri\target-asan"

# sccache (optional, 2026-11-30): caches rustc outputs keyed by args+env, so
# the instrumented tree survives target-dir wipes and ASAN flag A/B rolls.
# No-op when the binary is absent - builds fall back to plain rustc.
if (Test-Path "$env:USERPROFILE\.cargo\bin\sccache.exe") {
  $env:RUSTC_WRAPPER = 'sccache'
  Write-Host 'sccache: enabled (RUSTC_WRAPPER)' -ForegroundColor Cyan
}

# ---------- 3. ASAN flags ----------
# -Z sanitizer=address: instrument Rust code with ASAN checks
# -Z external-clangrt: skip Rust's built-in ASAN runtime, use NDK's instead
# -C link-arg=<libclang_rt.asan.so>: link the NDK's SHARED ASAN runtime by full
#   path. CRITICAL: -fsanitize=address alone does NOT work here (rustc drives
#   the linker in a way that never expands it to the runtime archive — verified
#   on-device 2026-11-29: every __asan_* symbol stayed UNDEFINED and dlopen
#   failed with "relocating failed: symbol not found: __asan_report_load1",
#   silently stalling the app on a blank native side). Passing the .so as a
#   link INPUT is driver-independent: it becomes a DT_NEEDED entry and the
#   runtime's interceptors resolve for our dlopen'd library.
$asanLib = "$ndk\llvm\lib\clang\15.0.4\lib\aarch64-linux-ohos"
$asanRt = "$asanLib\libclang_rt.asan.so"
$env:RUSTFLAGS = "-Z sanitizer=address -Z external-clangrt -C link-arg=$asanRt"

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
  # Set RUSTUP_TOOLCHAIN so cargo uses the pinned nightly (the +nightly prefix doesn't work with direct cargo.exe)
  $env:RUSTUP_TOOLCHAIN = $asanToolchain
  $cargoExe = "$env:USERPROFILE\.cargo\bin\cargo.exe"
  $args = $args | Where-Object { $_ -ne '+nightly' }  # remove +nightly, we use env var

  # Run cargo without PowerShell's stderr-as-error interference.
  # Stream to a log file so long builds (the monolith crate under ASAN
  # instrumentation takes >1h) can be tailed for progress; incremental
  # compilation resumes the top crate's rcgu units after an interruption.
  $log = Join-Path $repo 'asan-build.log'
  $cmdLine = "`"$cargoExe`" $($args -join ' ') > `"$log`" 2>&1"
  cmd /c $cmdLine 2>$null | Out-Null
  $exitCode = $LASTEXITCODE
  $output = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
  $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds)

  if ($exitCode -eq 0) {
    Write-Host "ASAN build PASSED (${elapsed}s)" -ForegroundColor Green
    if ($Build) {
      $so = "$env:CARGO_TARGET_DIR\aarch64-unknown-linux-ohos\$profile\liblightraw.so"
      $size = [math]::Round((Get-Item $so).Length / 1MB, 1)
      Write-Host "  output: $so ($size MB)" -ForegroundColor Green
      Write-Host "`nDeploy to device:" -ForegroundColor Cyan
      Write-Host "  1. powershell -File scripts\package-asan-hap.ps1   (swaps the .so into a HAP,"
      Write-Host "     packs libclang_rt.asan.so into libs/arm64-v8a/, debug-signs)"
      Write-Host "  2. hdc -t <target> install -r <asan.hap>"
      Write-Host "  3. Keep the screen awake (power-shell setmode 602) - the system freezes"
      Write-Host "     locked-screen apps and stalls the native load."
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
