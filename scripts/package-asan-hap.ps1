# package-asan-hap.ps1 — Assemble an ASAN-instrumented debug HAP from the release base HAP
#
# Flow:
#   1. Copy the newest injected release HAP (12 models + ORT + CANN already in)
#      to a work file.
#   2. Replace libs/arm64-v8a/liblightraw.so with the ASAN build from
#      scripts/build-asan-ohos.ps1 -Build (debug profile, unstripped).
#   3. If that .so has DT_NEEDED libclang_rt.asan.so (shared runtime link),
#      inject the NDK's libclang_rt.asan.so into libs/arm64-v8a/ as well.
#   4. Re-sign with .csr/sign-injected-hap.ps1 (debug config by default, so
#      test devices can hdc install -r over an existing debug install).
#
# Usage:
#   powershell -File scripts\package-asan-hap.ps1
#   powershell -File scripts\package-asan-hap.ps1 -SignConfig release
#
# Output: gen/ohos/entry/build/default/outputs/default/entry-default-asan.hap
param(
  [string]$SignConfig = 'debug'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$dev = "$env:LOCALAPPDATA\Programs\DevEco Studio"
$targetAbi = 'arm64-v8a'

# ---------- 1. inputs ----------
# The ASAN .so lives in the dedicated target-asan dir (build-asan-ohos.ps1
# 2026-11-30+). Keep the legacy shared-target path as a fallback so a build
# still finishing there is picked up, and filter candidates by the
# libclang_rt.asan.so DT_NEEDED marker so a NON-instrumented liblightraw.so
# produced by a regular build-ohos.ps1 run in the legacy dir can never be
# packaged by accident.
$readelf = "$ndk\llvm\bin\llvm-readelf.exe"
$asanSo = $null
foreach ($c in (@(
    "$repo\src-tauri\target-asan\aarch64-unknown-linux-ohos\debug\liblightraw.so",
    "$repo\src-tauri\target\aarch64-unknown-linux-ohos\debug\liblightraw.so"
  ) | Where-Object { Test-Path $_ } | Sort-Object { (Get-Item $_).LastWriteTime } -Descending)) {
  $needed = & $readelf -d $c 2>$null | Select-String 'NEEDED' | ForEach-Object { ($_ -split '\[')[1].TrimEnd(']') }
  if ($needed -contains 'libclang_rt.asan.so') { $asanSo = $c; break }
  Write-Host ("candidate rejected (no ASAN DT_NEEDED): {0}" -f $c) -ForegroundColor DarkGray
}
if (-not $asanSo) { throw "no ASAN liblightraw.so found in target-asan/ or target/ (run scripts\build-asan-ohos.ps1 -Build first)" }

# Newest injected HAP (build-ohos.ps1 already ran ORT/CANN/model injection on it).
# Exclude this script's own output and sign-injected leftovers from older runs is
# fine — same content, the entries are what matters.
$base = Get-ChildItem -Path "$repo\src-tauri\gen\ohos\entry\build\*\outputs\*\*.hap" -File |
  Where-Object { $_.Name -notmatch 'asan' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $base) { throw "no base HAP found — run scripts\build-ohos.ps1 first" }
$outDir = $base.DirectoryName
$work = Join-Path $outDir 'entry-default-asan-unsigned.hap'
$out = Join-Path $outDir 'entry-default-asan.hap'

Write-Host ("ASAN .so : {0} ({1:N1} MB)" -f $asanSo, ((Get-Item $asanSo).Length/1MB))
Write-Host ("base HAP : {0} ({1:N1} MB, {2})" -f $base.FullName, ($base.Length/1MB), $base.LastWriteTime)

# ---------- 2. inspect DT_NEEDED of the ASAN .so ----------
$needed = & $readelf -d $asanSo 2>$null | Select-String 'NEEDED' | ForEach-Object { ($_ -split '\[')[1].TrimEnd(']') }
$needSharedAsan = $needed -contains 'libclang_rt.asan.so'
Write-Host ("DT_NEEDED: {0}" -f ($needed -join ', '))
if ($needSharedAsan) { Write-Host '  -> shared ASAN runtime detected, libclang_rt.asan.so will be packed' -ForegroundColor Cyan }

# ---------- 3. zip surgery ----------
Copy-Item $base.FullName $work -Force
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::Open($work, 'Update')
try {
  $old = $zip.GetEntry("libs/$targetAbi/liblightraw.so")
  if ($old) { $old.Delete() }
  [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
    $zip, $asanSo, "libs/$targetAbi/liblightraw.so",
    [IO.Compression.CompressionLevel]::Optimal) | Out-Null
  Write-Host "swapped libs/$targetAbi/liblightraw.so -> ASAN build"

  if ($needSharedAsan) {
    $asanRt = "$ndk\llvm\lib\clang\15.0.4\lib\aarch64-linux-ohos\libclang_rt.asan.so"
    if (-not (Test-Path $asanRt)) { throw "libclang_rt.asan.so not found: $asanRt" }
    $oldRt = $zip.GetEntry("libs/$targetAbi/libclang_rt.asan.so")
    if ($oldRt) { $oldRt.Delete() }
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
      $zip, $asanRt, "libs/$targetAbi/libclang_rt.asan.so",
      [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    Write-Host "injected libs/$targetAbi/libclang_rt.asan.so"
  }
} finally { $zip.Dispose() }
Write-Host ("work HAP: {0} ({1:N1} MB)" -f $work, ((Get-Item $work).Length/1MB))

# ---------- 4. sign ----------
& powershell -NoProfile -ExecutionPolicy Bypass -File "$repo\.csr\sign-injected-hap.ps1" `
  -Config $SignConfig -InFile $work -OutFile $out
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $out)) { throw "signing failed" }
Write-Host ("`nASAN HAP ready: {0} ({1:N1} MB)" -f $out, ((Get-Item $out).Length/1MB)) -ForegroundColor Green
Write-Host "install: hdc -t <target> install -r `"$out`""
