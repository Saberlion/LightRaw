# relink-asan-ohos.ps1 — Re-link the ASAN liblightraw.so WITHOUT a full rebuild
#
# scripts/build-asan-ohos.ps1 -Build produces an instrumented .so whose ASAN
# runtime linkage depends on RUSTFLAGS at build time. If the .so was built
# with a runtime-less link (all __asan_* UNDEFINED - the -fsanitize=address
# link-arg never expands to the runtime when rustc drives the linker), this
# script recompiles ONLY the final crate (deps come from cache) and links the
# NDK's shared ASAN runtime in by full path:
#
#   cargo rustc --lib --target aarch64-unknown-linux-ohos -Z build-std=core,std \
#     -- -C link-arg=<ndk>/.../libclang_rt.asan.so
#
# Result: DT_NEEDED libclang_rt.asan.so; package-asan-hap.ps1 packs the
# runtime into the HAP automatically (DT_NEEDED detection).
#
# Usage: powershell -File scripts\relink-asan-ohos.ps1
# Runtime: minutes (monolith recompile reuses incremental CGU cache),
#          vs ~90 min for a full -Z sanitizer=address rebuild.
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$dev = "$env:LOCALAPPDATA\Programs\DevEco Studio"

# NDK's cmake/ninja (required for C build scripts if any re-run)
$env:Path = "$dev\sdk\default\openharmony\native\build-tools\cmake\bin;$env:Path"

# Cross-compilation env — must match build-asan-ohos.ps1 exactly, or cargo
# fingerprints diverge and the whole dependency tree rebuilds from scratch.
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

# Same pinned toolchain as build-asan-ohos.ps1 (asan-nightly-2026-11-28): the
# relink must run with the identical rustc version or the final crate's
# artifacts diverge from the tree's cache.
$env:RUSTUP_TOOLCHAIN = 'asan-nightly-2026-11-28'
# Same dedicated target dir as build-asan-ohos.ps1 (2026-11-30): the relink
# must operate on the instrumented tree's own cache, not the shared target/.
$env:CARGO_TARGET_DIR = "$repo\src-tauri\target-asan"
# sccache (optional): see build-asan-ohos.ps1.
if (Test-Path "$env:USERPROFILE\.cargo\bin\sccache.exe") {
  $env:RUSTC_WRAPPER = 'sccache'
  Write-Host 'sccache: enabled (RUSTC_WRAPPER)' -ForegroundColor Cyan
}

# RUSTFLAGS must be the ORIGINAL string used by build-asan-ohos.ps1's run
# (fingerprints), NOT the fixed one — the fix rides on the `--` extra arg
# below, which applies to the final crate only.
$asanLib = "$ndk\llvm\lib\clang\15.0.4\lib\aarch64-linux-ohos"
$env:RUSTFLAGS = "-Z sanitizer=address -Z external-clangrt -C link-arg=-fsanitize=address -C link-arg=-L$asanLib"
$rt = "$asanLib\libclang_rt.asan.so"

Write-Host "runtime: $rt"
Push-Location "$repo\src-tauri"
try {
  $cargoExe = "$env:USERPROFILE\.cargo\bin\cargo.exe"
  # --target is CRITICAL: without it cargo builds for the HOST, and host
  # units DO get RUSTFLAGS (build scripts fail to link: LNK2019 __asan_*).
  # With --target, RUSTFLAGS applies to target units only.
  $args = @('rustc', '--lib', '--target', 'aarch64-unknown-linux-ohos',
    '-Z', 'build-std=core,std', '--', "-C link-arg=$rt")
  Write-Host "cargo $($args -join ' ')"
  $log = "$repo\asan-relink.log"
  $cmdLine = "`"$cargoExe`" $($args -join ' ') > `"$log`" 2>&1"
  $start = Get-Date
  cmd /c $cmdLine 2>$null | Out-Null
  $exitCode = $LASTEXITCODE
  $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds)
  if ($exitCode -ne 0) {
    Write-Host "relink FAILED (exit $exitCode, ${elapsed}s):" -ForegroundColor Red
    Get-Content $log -Tail 25
    exit $exitCode
  }
  Write-Host "relink PASSED (${elapsed}s)" -ForegroundColor Green
  Get-Content $log -Tail 2
} finally {
  Pop-Location
  Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
  Remove-Item Env:RUSTUP_TOOLCHAIN -ErrorAction SilentlyContinue
}
