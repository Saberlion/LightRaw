# build-ohos.ps1 — RapidRAW OpenHarmony HAP build (in-repo, self-contained; Windows host)
#
# Lives at scripts/build-ohos.ps1 so it survives TEMP cleanup; repo root is derived
# from this script's location. Machine-local prerequisites still apply (porting doc
# docs/porting/HARMONYOS_PORTING.md section 8): DevEco Studio, ohos-devstudio junctions,
# ~/.cargo/bin clang wrappers, cargo-tauri (feat/open-harmony fork), ohrs,
# and the ONNX Runtime source submodule (git submodule update --init --recursive).
#
# Design goals:
#   1. FAIL FAST  — preflight checks stop before the long build if the environment is broken;
#                   the first failing stage aborts the script and prints the log tail.
#   2. NO HANGS   — every stage runs through a generated .cmd runner with FILE redirection
#                   (immune to the hvigor daemon pipe-holding hang, porting doc 6.3),
#                   under a watchdog that kills the whole process tree on timeout.
#                   A heartbeat prints log growth so a long build never looks stuck.
#
# Usage (from repo root):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-ohos.ps1
#   powershell ... -File scripts\build-ohos.ps1 -TimeoutSec 3600
#   powershell ... -File scripts\build-ohos.ps1 -Target x86_64            # DevEco emulator
#   powershell ... -File scripts\build-ohos.ps1 -SkipBuild                # re-inject ORT only
#   powershell ... -File scripts\build-ohos.ps1 -Release                  # release profile (AppGallery submission)
#   powershell ... -File scripts\build-ohos.ps1 -Release -ModelsDir D:\models  # bundle models from a custom dir
#   powershell ... -File scripts\build-ohos.ps1 -Release -Lto fat        # release with the manifest's fat LTO (AGC submission)
#   powershell ... -File scripts\build-ohos.ps1 -ExtraArgs @('--','--features','tethering')  # passthrough
param(
  [int]$TimeoutSec = 1800,
  [string[]]$ExtraArgs = @(),
  [string]$Target = 'aarch64',   # aarch64 (devices) | x86_64 (DevEco emulator) | armv7
  [switch]$Release,              # release profile; default is debug (-d). ORT injection is always target-ABI-only and foreign ABI dirs are purged.
                                  # -Release ALSO bundles the high-frequency AI model set into resources/rawfile/models/
                                  # (see $releaseModels below; debug builds ship none and load models via download/sideload).
  [string]$ModelsDir = '',        # local dir with model files to bundle (release only). Default: src-tauri\libs\ohos\models (gitignored, machine-local)
  [switch]$AllowMissingNpuModels, # release only: downgrade "NPU model missing" from a hard failure to a warning. The NPU models have no
                                  # download URL, so a release HAP built without one silently runs that feature on CPU.
  [switch]$AllowUnverifiedNpuModels, # release only: skip the size/SHA-256 check of the bundled models against scripts\npu-models.manifest.json
  [switch]$SkipBuild,            # skip the cargo stage; only inject ORT + report (HAP must already exist)
  [switch]$SkipOrtBuild,         # do not build ONNX Runtime from source (use an existing libs/ohos/<abi>/libonnxruntime.so)
  [switch]$RebuildOrt,           # force a clean ONNX Runtime source build
  [switch]$ResetHvigor,          # kill hvigor daemons first; default is to REUSE the warm daemon (~20-25 s faster per build). Use when a build hangs on a stale daemon.
  [switch]$NoTethering,          # build without the tethering feature (default ON since the phone Connect tab needs it; docs/porting/OHOS_USB_TETHERING_PLAN.md)
  [ValidateSet('thin', 'fat')]
  [string]$Lto = 'thin'          # release-profile LTO override (CARGO_PROFILE_RELEASE_LTO). Default 'thin': ThinLTO
                                  # partitions + codegens in parallel, cutting minutes off every -Release link vs the
                                  # fat `lto = true` in Cargo.toml at ~1-2% runtime cost. Pass -Lto fat to restore the
                                  # manifest fat LTO (AGC submission builds). The default debug build uses the dev
                                  # profile, which never LTOs - the setting only applies to -Release runs.
)
$ErrorActionPreference = 'Stop'
$repo = (Split-Path -Parent $PSScriptRoot)
$logDir = "$env:TEMP\opencode"
# Canonical name is kept for humans grepping the "latest" build log, but stages
# never redirect into it directly: the hvigor daemons that cargo-tauri spawns
# INHERIT the redirect handle and keep it open forever, so the next build's `>`
# hits a sharing violation, silently skips the whole command, and cmd still
# exits 0 - the stage "succeeds" in ~11 s having built nothing (measured
# 2026-11-22, twice, caught by the log check in Invoke-Stage). Each stage run
# therefore writes its own timestamped log; the canonical file is refreshed
# afterwards as a plain copy.
$log = "$logDir\ohos-build-auto.log"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

function Fail([string]$msg) { Write-Host "!! $msg" -ForegroundColor Red; exit 1 }

# ---------- stage runner: fail-fast + watchdog + heartbeat ----------
function Invoke-Stage {
  param([string]$Name, [string]$Cmd, [int]$StageTimeoutSec)
  $runner = "$logDir\stage-$Name.cmd"
  # Unique log per invocation: see the note at $log above. Long-lived daemon
  # children inherit this handle, and a reused name would be locked the next
  # time around - the direct cause of the silent-skip bug.
  $runLog = "$logDir\ohos-build-$Name-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
  $body = "@echo off`r`ncd /d ""$repo""`r`n$Cmd > ""$runLog"" 2>&1`r`nexit /b %ERRORLEVEL%"
  Set-Content -Path $runner -Value $body -Encoding ASCII
  Write-Host "==> [$Name] started (watchdog ${StageTimeoutSec}s, log $runLog)"
  $startedAt = Get-Date
  $p = Start-Process -FilePath $runner -PassThru -WindowStyle Hidden
  $deadline = (Get-Date).AddSeconds($StageTimeoutSec)
  $lastLen = -1
  while (-not $p.HasExited) {
    if ((Get-Date) -gt $deadline) {
      Write-Host "!! [$Name] TIMEOUT after ${StageTimeoutSec}s — killing process tree" -ForegroundColor Red
      taskkill /T /F /PID $p.Id 2>$null | Out-Null
      Get-Content $runLog -Tail 30 -ErrorAction SilentlyContinue | Write-Host
      exit 124
    }
    Start-Sleep -Seconds 10
    $len = (Get-Item $runLog -ErrorAction SilentlyContinue).Length
    if ($len -and $len -ne $lastLen) { Write-Host "    [$Name] ... in progress, log $([math]::Round($len/1KB)) KB"; $lastLen = $len }
  }
  if ($p.ExitCode -ne 0) {
    Write-Host "!! [$Name] FAILED exit=$($p.ExitCode) — last 45 log lines:" -ForegroundColor Red
    Get-Content $runLog -Tail 45 -ErrorAction SilentlyContinue | Write-Host
    exit $p.ExitCode
  }
  # Lie detector: the cmd redirects ALL stage output into $runLog with `>`, so
  # that file must exist and be fresh. If it does not, the command body never
  # ran (observed 2026-11-22: a locked log made the stage "succeed" in 11 s
  # without cargo writing a single byte). A skipped build must never look green.
  $logItem = Get-Item $runLog -ErrorAction SilentlyContinue
  if (-not $logItem -or $logItem.LastWriteTime -lt $startedAt.AddSeconds(-2)) {
    Write-Host "!! [$Name] STAGE LIE DETECTED: exit code 0 but $runLog was not written" -ForegroundColor Red
    Write-Host "   Probable cause: an orphaned build still holds locks (check Get-Process cargo,rustc and the hvigor node/java daemons), or the redirect target is unwritable." -ForegroundColor Red
    exit 130
  }
  # Refresh the canonical "latest" log for humans/tools grepping it. The daemons
  # hold handles to PREVIOUS run logs, not this one, so the copy normally
  # succeeds; if something still locks the target, the timestamped log above
  # remains authoritative.
  try { Copy-Item $runLog $log -Force -ErrorAction Stop } catch { Write-Host "    (could not refresh $log : $($_.Exception.Message))" -ForegroundColor DarkGray }
  # Retention: the per-run logs add up (~25 KB each); keep the newest 20.
  Get-ChildItem $logDir -Filter 'ohos-build-*.log' -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -Skip 20 |
    Remove-Item -Force -ErrorAction SilentlyContinue
  Write-Host "OK  [$Name]"
}

# ---------- 0. hygiene: hvigor daemon ----------
# Reusing a warm hvigor daemon saves ~20-25 s per build (daemon start-up was a
# third of a no-change run). The old default killed every hvigor node/java
# process unconditionally, which was a workaround for a stale-daemon hang
# (porting doc 6.3) - keep that available via -ResetHvigor instead of paying the
# cost on every build.
# A warm daemon keeps the environment of the build that started it, including
# LIGHTRAW_BUILD_MODE: after a -Release build, the next default build reused the
# release daemon and silently packaged a release-profile liblightraw.so (no
# devtools socket; 2026-12-29). Daemons are therefore recycled whenever the
# build mode changes; the last mode is remembered in a small state file.
$buildMode = if ($Release) { 'release' } else { 'debug' }
$modeState = Join-Path $env:TEMP 'opencode\ohos-build-mode.txt'
$lastMode = if (Test-Path $modeState) { (Get-Content $modeState -Raw).Trim() } else { '' }
if ($ResetHvigor -or $lastMode -ne $buildMode) {
  if ($lastMode -ne $buildMode) { Write-Host "hvigor daemon mode '$lastMode' -> '$buildMode': recycling the daemon" }
  Get-CimInstance Win32_Process -Filter "name='node.exe' or name='java.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'hvigor' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; Write-Host "killed stale hvigor daemon PID $($_.ProcessId)" }
}
New-Item -ItemType Directory -Force -Path (Split-Path $modeState) | Out-Null
Set-Content -Path $modeState -Value $buildMode -NoNewline

# ---------- 1. environment (self-contained; mirrors porting doc section 8) ----------
# DevEco Studio location: system-wide install first, per-user install
# (DevEco 26 installs to %LOCALAPPDATA%\Programs by default) as fallback.
$dev = 'C:\Program Files\Huawei\DevEco Studio'
if (-not (Test-Path "$dev\jbr\bin\java.exe")) {
  $dev = "$env:LOCALAPPDATA\Programs\DevEco Studio"
  if (-not (Test-Path "$dev\jbr\bin\java.exe")) { Fail "DevEco Studio not found (neither Program Files nor $dev)" }
  Write-Host "using per-user DevEco Studio: $dev"
}
# cargo-mobile2 (feat/ohos) resolves ohpm.bat / its OHOS_HOME fallback from
# DEV_ECO_STUDIO_INSTALL_PATH, defaulting to the Program Files location that
# DevEco 26 no longer uses — point it at whichever install we detected above.
$env:DEV_ECO_STUDIO_INSTALL_PATH = $dev
$vscmake = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake'
$env:OHOS_HOME = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony"
$env:OHOS_NDK_HOME = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$env:DEVECO_SDK_HOME = "$env:USERPROFILE\ohos-devstudio\sdk"
$env:JAVA_HOME = "$dev\jbr"
$env:Path = "$vscmake\CMake\bin;$vscmake\Ninja;$dev\tools\ohpm\bin;$dev\tools\hvigor\bin;$dev\jbr\bin;$env:USERPROFILE\.cargo\bin;C:\Program Files\nodejs;" + $env:Path
$env:CMAKE_TOOLCHAIN_FILE = "$repo\src-tauri\ohos\ohos-toolchain.cmake"
$env:CMAKE_GENERATOR = 'Ninja'
$env:ORT_SKIP_DOWNLOAD = '1'
$env:ORT_DYLIB_PATH = 'libonnxruntime.so'
# cc-rs per-target env vars — map CLI short target name to the full rust triple
$_triple = @{ 'aarch64' = 'aarch64-unknown-linux-ohos'; 'armv7' = 'armv7-unknown-linux-ohos'; 'x86_64' = 'x86_64-unknown-linux-ohos' }[$Target]
if (-not $_triple) { Fail "unknown -Target '$Target' (expected aarch64|armv7|x86_64)" }
$_t = $_triple -replace '-', '_'
Set-Item -Path "Env:CC_$_t"  -Value "$env:USERPROFILE\.cargo\bin\$_triple-clang.cmd"
Set-Item -Path "Env:CXX_$_t" -Value "$env:USERPROFILE\.cargo\bin\$_triple-clang++.cmd"
Set-Item -Path "Env:AR_$_t"  -Value "$env:USERPROFILE\.cargo\bin\$_triple-ar.cmd"
# ohos-toolchain.cmake arch selector (defaults to aarch64 when unset)
$env:OHOS_ARCH = $Target
$env:RUSTUP_DIST_SERVER = 'https://mirrors.ustc.edu.cn/rust-static'
$env:NO_COLOR = '1'
# cargo tauri / ohrs invoke cargo from the repo root, which does not see
# src-tauri/rust-toolchain.toml; pin the toolchain from it explicitly so the
# app crate's rust-version (1.100 since upstream v1.7.4) is satisfied.
$toolchainFile = "$repo\src-tauri\rust-toolchain.toml"
if (Test-Path $toolchainFile) {
  $channel = (Select-String -Path $toolchainFile -Pattern 'channel\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
  if ($channel) { $env:RUSTUP_TOOLCHAIN = $channel }
}

# ---------- 2. preflight: fail in seconds, not after a 20-minute build ----------
if (-not (Test-Path "$repo\src-tauri\tauri.conf.json")) { Fail "repo path broken: $repo" }
if (-not (Test-Path "$repo\src-tauri\ohos\ohos-toolchain.cmake")) { Fail "missing ohos-toolchain.cmake" }
if (-not (Test-Path "$repo\node_modules")) { Fail "node_modules missing — run 'npm.cmd install' at repo root first" }
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Fail "cargo not on PATH (rustup broken?)" }
if (-not (Test-Path "$env:USERPROFILE\.cargo\bin\cargo-tauri.exe")) { Fail "cargo-tauri (feat/open-harmony fork) not installed" }
if (-not (Test-Path "$env:USERPROFILE\.cargo\bin\ohrs.exe")) { Fail "ohrs not installed" }
if (-not (Get-Command java -ErrorAction SilentlyContinue)) { Fail "java not on PATH — PackageHap needs it (DevEco jbr)" }
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Fail "node not on PATH" }
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Fail "cmake not on PATH" }
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) { Fail "ninja not on PATH" }
if (-not (Test-Path "$env:OHOS_NDK_HOME\llvm\bin\clang.exe")) { Fail "OHOS NDK clang unreachable via $env:OHOS_NDK_HOME (junction broken?)" }
if (-not (Test-Path "$env:USERPROFILE\.cargo\bin\$_triple-clang.cmd")) { Fail "missing wrapper $_triple-clang.cmd in ~/.cargo/bin (see docs 6.1)" }
if (-not (Test-Path "$env:DEVECO_SDK_HOME\default\sdk-pkg.json")) { Fail "DEVECO_SDK_HOME has no default\sdk-pkg.json — hvigor will hit 00303312" }
if (-not $SkipOrtBuild -and -not (Test-Path "$repo\src-tauri\vendor\onnxruntime\cmake\CMakeLists.txt")) {
  Fail "ONNX Runtime source submodule missing - run: git submodule update --init --recursive"
}
# env.rs derives DEVECO_SDK_HOME as parent3(OHOS_HOME) — verify that exact computation
$p3 = Split-Path (Split-Path (Split-Path $env:OHOS_HOME -Parent) -Parent) -Parent
if (-not (Test-Path "$p3\default\sdk-pkg.json")) { Fail "parent3(OHOS_HOME) = $p3 is not a valid SDK root — env.rs DEVECO_SDK_HOME derivation will break (junction ohos-devstudio\default missing?)" }
Write-Host "preflight OK"

# ---------- 2.5 ONNX Runtime from source (pinned submodule) ----------
$targetAbi = @{ 'aarch64' = 'arm64-v8a'; 'armv7' = 'armeabi-v7a'; 'x86_64' = 'x86_64' }[$Target]
if (-not $SkipOrtBuild) {
  $ortSo = "$repo\src-tauri\libs\ohos\$targetAbi\libonnxruntime.so"
  $ortStamp = "$repo\src-tauri\libs\ohos\$targetAbi\onnxruntime-source.txt"
  # The stamp marks a library produced by build-ort-ohos.ps1. A .so without it
  # is a leftover prebuilt binary, which this branch no longer supports.
  if ($RebuildOrt -or -not (Test-Path $ortSo) -or -not (Test-Path $ortStamp)) {
    $ortCmd = 'powershell -NoProfile -ExecutionPolicy Bypass -File "' + "$repo\scripts\build-ort-ohos.ps1" + '" -Target ' + $Target
    if ($RebuildOrt) { $ortCmd += ' -Clean' }
    Invoke-Stage -Name 'ort-build' -Cmd $ortCmd -StageTimeoutSec 5400
  } else {
    Write-Host "using existing source-built ONNX Runtime: $ortSo (pass -RebuildOrt to rebuild)"
  }
}

# ---------- 2.5b libgphoto2 tethering stack (vendored pins) ----------
# Same pattern as ORT above: build from the pinned submodules when the libs
# are missing (docs/porting/OHOS_USB_TETHERING_PLAN.md §4.1), then point the Rust
# link path at the HAP libs dir. Tethering is optional at runtime (AI-style
# graceful degradation), so the stack build is only mandatory with the feature
# on — which is the default for this script.
if (-not $NoTethering) {
  $gphotoSo = "$repo\src-tauri\libs\ohos\$targetAbi\libgphoto2.so"
  if (-not (Test-Path $gphotoSo)) {
    Invoke-Stage -Name 'gphoto-build' -Cmd ('powershell -NoProfile -ExecutionPolicy Bypass -File "' + "$repo\scripts\build-gphoto-ohos.ps1" + '" -Target ' + $Target) -StageTimeoutSec 2700
  } else {
    Write-Host "using existing gphoto stack: $gphotoSo (delete or -Clean via build-gphoto-ohos.ps1 to rebuild)"
  }
  # gphoto2-sys build.rs link directives (shell-only env; AGENTS.md red line:
  # never commit these to .cargo/config.toml).
  $env:GPHOTO2_LIB_DIR = "$repo\src-tauri\libs\ohos\$targetAbi"
  $env:GPHOTO2_INCLUDE_DIR = "$repo\src-tauri\target\gphoto-ohos\$Target\prefix\include"
}

# ---------- 2.9 sync the store manifest version ----------
# `gen/ohos` is generated once by `tauri ohos init` and never refreshed, so the
# AppScope version otherwise stays at whatever that first init wrote (1.6.7 /
# 10607) while the app itself ships 1.7.0. tauri.conf.json is the authoritative
# version here - package.json carries none.
$appJson5 = "$repo\src-tauri\gen\ohos\AppScope\app.json5"
$tauriConf = "$repo\src-tauri\tauri.conf.json"
if ((Test-Path $appJson5) -and (Test-Path $tauriConf) -and -not $SkipBuild) {
  $appVersion = (Get-Content $tauriConf -Raw | ConvertFrom-Json).version
  if ($appVersion -match '^(\d+)\.(\d+)\.(\d+)') {
    $vName = "$($Matches[1]).$($Matches[2]).$($Matches[3])"
    $vCode = [int]$Matches[1] * 10000 + [int]$Matches[2] * 100 + [int]$Matches[3]
    $appText = [System.IO.File]::ReadAllText($appJson5)
    $appText = $appText -replace '"versionCode"\s*:\s*\d+', "`"versionCode`": $vCode"
    $appText = $appText -replace '"versionName"\s*:\s*"[^"]*"', "`"versionName`": `"$vName`""
    [System.IO.File]::WriteAllText($appJson5, $appText, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "AppScope version synced from tauri.conf.json: $vName ($vCode)"
  }
}

# ---------- 2.91 sync the OHOS app icons ----------
# `tauri ohos init` copies the tauri fork's DEFAULT template icons (static
# files under templates/mobile/open-harmony/*/media) — it never derives them
# from src-tauri/icons/ (icon.rs only generates Android mipmaps). The LightRaw
# branded launcher/layered/start icons live in the tracked
# src-tauri/ohos/icons/ and are pushed into gen here so a fresh clone rebuilt
# after `tauri ohos init` keeps the store-consistent icon set. gen is never
# refreshed by the CLI, so this re-syncs on every run; edit icons ONLY in
# src-tauri/ohos/icons/ (direct gen edits are overwritten).
$ohosIcons = "$repo\src-tauri\ohos\icons"
$genAppScopeMedia = "$repo\src-tauri\gen\ohos\AppScope\resources\base\media"
$genEntryMedia = "$repo\src-tauri\gen\ohos\entry\src\main\resources\base\media"
if ((Test-Path $ohosIcons) -and (Test-Path $genAppScopeMedia) -and (Test-Path $genEntryMedia)) {
  foreach ($n in @('background.png', 'foreground.png')) {
    Copy-Item "$ohosIcons\$n" "$genAppScopeMedia\$n" -Force
    Copy-Item "$ohosIcons\$n" "$genEntryMedia\$n" -Force
  }
  Copy-Item "$ohosIcons\startIcon.png" "$genEntryMedia\startIcon.png" -Force
  Write-Host 'OHOS app icons synced from src-tauri/ohos/icons'
} elseif (Test-Path $genAppScopeMedia) {
  Fail "gen/ohos exists but $ohosIcons is missing (tracked icon source)"
}

# ---------- 2.92 sync the ArkTS bridge sources + module manifest ----------
# Same delivery problem as the icons above: hvigor only compiles gen/ohos,
# and `tauri ohos init` writes the fork's VANILLA templates there exactly
# once (never refreshed). The customized bridge layer is tracked in
# src-tauri/ohos/ and pushed into gen on every build:
#   module.template.json5     -> 11 requestPermissions, viewData/sendData
#                                 want-filters, backgroundModes dataTransfer
#   EntryAbility.template.ets -> runtime permission requests, WantAgent
#                                 continuous task, network-state re-pull
#   Index-page.template.ets   -> back-gesture bridge page
#   string.template.json      -> permission-description strings ($string:perm_*)
#                                 referenced by module.json5's requestPermissions;
#                                 vanilla init does not create them, so a fresh
#                                 clone dies in hvigor CompileResource without
#                                 this sync (Resource Pack Error 11211120)
# gen is NEVER authoritative: direct gen edits are overwritten here - edit
# the tracked templates instead (this replaces the old two-copy manual sync
# rule from the AGC remediation doc).
$ohosBridge = "$repo\src-tauri\ohos"
$genEtsEntry = "$repo\src-tauri\gen\ohos\entry\src\main\ets\entryability"
$genEtsPages = "$repo\src-tauri\gen\ohos\entry\src\main\ets\pages"
$genModule = "$repo\src-tauri\gen\ohos\entry\src\main\module.json5"
$genStrings = "$repo\src-tauri\gen\ohos\entry\src\main\resources\base\element\string.json"
if ((Test-Path $genEtsEntry) -and (Test-Path $genEtsPages)) {
  foreach ($pair in @(
      @{ src = "$ohosBridge\module.template.json5";     dst = $genModule },
      @{ src = "$ohosBridge\EntryAbility.template.ets"; dst = "$genEtsEntry\EntryAbility.ets" },
      @{ src = "$ohosBridge\Index-page.template.ets";   dst = "$genEtsPages\Index.ets" },
      @{ src = "$ohosBridge\string.template.json";      dst = $genStrings },
      @{ src = "$ohosBridge\hvigorfile.template.ts";    dst = "$repo\src-tauri\gen\ohos\entry\hvigorfile.ts" }
    )) {
    if (-not (Test-Path $pair.src)) { Fail "missing tracked bridge source: $($pair.src)" }
    Copy-Item $pair.src $pair.dst -Force
  }
  Write-Host 'OHOS ArkTS bridge synced from src-tauri/ohos (module.json5 + EntryAbility + Index)'
}

# ---------- 2.93 disable ArkWeb page-level pinch-zoom ----------
# The editor's canvas has its own pointer-based pinch-zoom. ArkWeb's Web
# component defaults to zoomAccess(true), which also zooms the whole page when
# two fingers pinch over the analysis/waveform panel (the viewport meta alone
# does not stop it). Patch the installed @ohos-rs/ability Web builder before
# hvigor compiles the ArkTS sources.
$webviewPatch = Join-Path $PSScriptRoot 'patch-ohos-webview-zoom.ps1'
if (Test-Path $webviewPatch) {
  & $webviewPatch
} else {
  Fail "missing tracked OHOS WebView patch: $webviewPatch"
}

# ---------- 3. build (single cargo stage; cargo/ohrs/hvigor failures all surface via exit code) ----------
if (-not $SkipBuild) {
  # Release-profile LTO override (default thin): Cargo.toml pins fat `lto = true` +
  # codegen-units = 1, which merges the whole dependency tree (tauri + wgpu + rawler +
  # tokenizers + ort) into ONE module that is codegen'd serially - the dominant cost of
  # every -Release link. CARGO_PROFILE_RELEASE_LTO=thin switches the release profile to
  # ThinLTO: cross-crate optimization is largely retained while codegen runs in parallel
  # across ThinLTO partitions. The env var propagates to BOTH cargo stages the tauri CLI
  # spawns (its own cargo stage and ohrs, which must also receive --release below), and
  # is inert for the default debug build (dev profile has no LTO). -Lto fat restores
  # the Cargo.toml manifest value for AGC submission builds.
  $env:CARGO_PROFILE_RELEASE_LTO = $Lto
  # ThinLTO partitions on its own but still honors the manifest's codegen-units=1,
  # which serializes the app crate's codegen; relax it only in thin mode so -Lto fat
  # keeps the exact manifest profile (CGU=1) for AGC submissions.
  if ($Lto -eq 'thin') { $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16' }
  if ($Release) { Write-Host "release profile LTO: $Lto (CARGO_PROFILE_RELEASE_LTO; -Lto fat restores the manifest fat LTO)" }
  # Release needs the runner passthrough: the tauri CLI's own cargo stage
  # follows -d/--debug, but the ohrs stage (which places the .so that hvigor
  # packages) defaults to dev unless it receives --release via `--` args.
  #
  # Feature consistency across BOTH cargo passes (fix, 2026-11-29): the tauri CLI
  # runs its own "initial build to initialize plugins" first, whose features come
  # from -f/--features BEFORE the separator; the hvigor-side ws-callback pass then
  # reads the `--`-passthrough args. Feeding tethering only after `--` made the
  # two passes compile DIFFERENT units ([default] vs [default,tethering]): the app
  # crate (the single biggest compile in the tree) was built twice per run and each
  # pass left the other's fingerprint stale, so neither cache ever survived to the
  # next build (fingerprint evidence: lib-lightraw.json features alternated between
  # builds while the [default] unit dir kept vanishing). -f before the separator
  # aligns the initial pass with the `--`-passthrough; cargo merges duplicate
  # --features flags, so both spellings can coexist.
  # BUG-2026-12-01-02: stale foreign-ABI artifacts under gen/ohos/entry/libs
  # (e.g. a 409 MB x86_64 librapidraw_lib.so left by an emulator build) get
  # packed into every intermediate HAP and only purged afterwards. Drop
  # non-target ABIs up front so the intermediate package stays single-ABI.
  $entryLibs = "$repo\src-tauri\gen\ohos\entry\libs"
  if (Test-Path $entryLibs) {
    Get-ChildItem -Path $entryLibs -Directory | Where-Object { $_.Name -ne $targetAbi } | ForEach-Object {
      Write-Host "purging stale foreign ABI dir before build: $($_.FullName)"
      Remove-Item -Recurse -Force $_.FullName
    }
  }
  # Release: hvigorfile.ts (synced from src-tauri/ohos/hvigorfile.template.ts) reads
  # LIGHTRAW_BUILD_MODE and forwards --release to dev-eco-studio-script itself, so the
  # old `-- --release` passthrough is no longer needed - keeping BOTH would duplicate
  # the flag. The CLI's own cargo pass already resolves Release from the absence of -d.
  $env:LIGHTRAW_BUILD_MODE = if ($Release) { 'release' } else { 'debug' }
  $featureArgs = if ($NoTethering) { @() } else { @('-f', 'tethering') }
  if ($Release) {
    $buildArgs = @('cargo', 'tauri', 'ohos', 'build', '-t', $Target) + $featureArgs + @('--') + $ExtraArgs
  } else {
    $buildArgs = @('cargo', 'tauri', 'ohos', 'build', '-d', '-t', $Target) + $featureArgs + $ExtraArgs + @('--')
  }
  if (-not $NoTethering) { $buildArgs += @('--features', 'tethering') }
  Invoke-Stage -Name 'ohos-build' -Cmd ($buildArgs -join ' ') -StageTimeoutSec $TimeoutSec
}

# ---------- 3.5 inject ORT into the HAP (target ABI only) ----------
# ohrs build WIPES entry/libs/<abi>/ before copying the cargo dylib, so a .so placed
# there never survives into the HAP. The only channel is post-package zip injection.
# ORT is built from the pinned source submodule by section 2.5 and installed at
# src-tauri/libs/ohos/<abi>/libonnxruntime.so.
# Only the build target's ABI gets ORT; foreign ABI dirs (stale .so left behind by
# earlier builds of other targets, e.g. x86_64 emulator libs inside an aarch64
# package) are purged so store submissions ship clean and single-ABI.
# hvigor emits *-unsigned.hap when no signingConfig applies, or *-signed.hap when the
# build-profile signingConfig makes SignHap run. Entry content is identical either way
# (the signing block lives outside the zip entries). The ORT injection below rewrites
# the zip via .NET Update mode, which drops any signing block — pack-app.ps1 re-signs
# afterwards, so both names are valid injection targets. Debug-signed leftovers are
# excluded by name.
$hap = Get-ChildItem -Path "$repo\src-tauri\gen\ohos\entry\build\*\outputs\*\*.hap" -File -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -notmatch 'debug' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $hap) { Fail "no *.hap found under gen/ohos/entry/build (build first, or drop -SkipBuild)" }

Add-Type -AssemblyName System.IO.Compression.FileSystem
# HAP abi -> OHOS NDK triple (for libc++_shared.so, the runtime dependency of libonnxruntime.so)
$ndkLibcxx = @{
  'arm64-v8a'   = "$env:OHOS_NDK_HOME\llvm\lib\aarch64-linux-ohos\libc++_shared.so"
  'armeabi-v7a' = "$env:OHOS_NDK_HOME\llvm\lib\armv7-linux-ohos\libc++_shared.so"
  'x86_64'      = "$env:OHOS_NDK_HOME\llvm\lib\x86_64-linux-ohos\libc++_shared.so"
}
$zip = [IO.Compression.ZipFile]::Open($hap.FullName, 'Update')
try {
  $foreign = @($zip.Entries | Where-Object { $_.FullName -like 'libs/*' -and ($_.FullName.Split('/')[1]) -ne $targetAbi })
  if ($foreign) {
    $foreign | ForEach-Object { $_.Delete() }
    Write-Host "purged foreign ABI entries from HAP libs/: $(($foreign | ForEach-Object { $_.FullName }) -join ', ')"
  }
  # AGC "package contains debug information" rejection (2026-10-11): hvigor's
  # ArkTS build packages ets/sourceMaps.map (EntryAbility sourcemap) into the
  # HAP. Store submissions must not carry it - delete the entry when present
  # (release buildMode usually omits it; this is the deterministic guarantee).
  # Note: the source-built libonnxruntime.so under src-tauri/libs/ohos/<abi>/
  # must also be stripped (llvm-strip --strip-unneeded) - AGC scans .so files
  # for DWARF sections; a backup of the unstripped original sits beside it.
  $srcMap = $zip.GetEntry('ets/sourceMaps.map')
  if ($srcMap) {
    $srcMap.Delete()
    Write-Host "removed ets/sourceMaps.map from HAP (AGC debug-info rule)"
  }
  $ortSrc = "$repo\src-tauri\libs\ohos\$targetAbi\libonnxruntime.so"
  if (Test-Path $ortSrc) {
    $old = $zip.GetEntry("libs/$targetAbi/libonnxruntime.so")
    if ($old) { $old.Delete() }
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
      $zip, $ortSrc, "libs/$targetAbi/libonnxruntime.so",
      [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    # libonnxruntime.so needs libc++_shared.so; cmake only ships it for the
    # arch it built (arm64-v8a), so supply the NDK one when the HAP lacks it.
    if (-not $zip.GetEntry("libs/$targetAbi/libc++_shared.so") -and (Test-Path $ndkLibcxx[$targetAbi])) {
      [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $zip, $ndkLibcxx[$targetAbi], "libs/$targetAbi/libc++_shared.so",
        [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
    Write-Host "ORT injected into HAP libs/$targetAbi/"
  } else {
    Write-Host "no source-built libonnxruntime.so under src-tauri/libs/ohos/$targetAbi - HAP ships without ORT (AI degrades gracefully)"
  }
  # libgphoto2 tethering stack (docs/porting/OHOS_USB_TETHERING_PLAN.md). The two core
  # libs ride in via the cargo stage's DT_NEEDED copy; the usb1 io driver and
  # the camlibs are dlopen'd at runtime from CAMLIBS/IOLIBS (lib.rs setup points
  # both at the app lib dir), so they need the same post-package injection
  # channel as ORT. Inject all six deterministically (idempotent).
  $gphotoLibs = Get-ChildItem -Path "$repo\src-tauri\libs\ohos\$targetAbi" -Filter 'libgphoto*.so' -File -ErrorAction SilentlyContinue
  foreach ($g in $gphotoLibs) {
    $old = $zip.GetEntry("libs/$targetAbi/$($g.Name)")
    if ($old) { $old.Delete() }
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
      $zip, $g.FullName, "libs/$targetAbi/$($g.Name)",
      [IO.Compression.CompressionLevel]::Optimal) | Out-Null
    Write-Host "gphoto lib injected into HAP libs/$targetAbi/: $($g.Name)"
  }
  # CANN vendor libs (machine-local, same provisioning channel as ORT).
  # The HCL facade AND libai_fmk_tensor.so ride in the HAP, each with its
  # full transitive dependency closure. The facade is the one CANN piece
  # an app process cannot reach by name: /vendor/lib64/passthrough/ is
  # outside every searchable namespace, and files dropped into the app
  # lib dir post-install fail OHOS XPM code-signing (mmap EACCES) - so it
  # must ride inside the HAP. libai_fmk_tensor.so is nominally reachable
  # via /vendor/lib64/passthrough/indirect/, but the facade lazily
  # dlopens it by soname from moduleNs_default (app context) at
  # NDTensorBuffer creation, and that dlopen only succeeds when the
  # soname is already in moduleNs_default's loaded list or dirs - a copy
  # pre-loaded into the rich system namespace (where a bare-soname dlopen
  # of an indirect/ resident lands first) gets REJECTED with errno=2
  # (device-verified) - so tensor must load from the app lib dir too.
  # App-lib-dir loads land in moduleNs_default, whose dependency search
  # covers the app lib dir only - NOT the chipset-*/platformsdk subdirs
  # where this ROM keeps libhilog/libsec_shared etc., and not even
  # /system/lib64 root (the platform libc++.so symlink fails there with
  # errno=2; only loader-provided libc.so resolves) - so both closures
  # run down to leaf system libs, C++ runtime included (device-verified
  # level by level). Everything else - core, the _impl chain and the
  # whole vendor closure - is pulled into the rich default ns by
  # load_api's absolute-path dlopens from indirect/, where chipset
  # dirs ARE searchable (device-verified: libnpu_ai_fmk_om/libgraph/
  # libai_fmk_base all load with zero packing; the _impl chain must
  # NOT be packed, an app-dir copy would load it into moduleNs_default
  # and break it instead).
  #
  # Two namespace rules learned the hard way (T6/T7 device evidence):
  # - DT_NEEDED deps of app-dir (moduleNs_default) libs may be
  #   satisfied cross-namespace by copies the system stack already
  #   loaded in the default ns (T7: packed hilog/ffrt/ubsan/etc. never
  #   got mapped - the platformsdk/ndk copies satisfied them).
  # - Lazy dlopen() issued from moduleNs_default code resolves against
  #   ndk dirs + the app dir ONLY (no rich fallback), and a copy of the
  #   same soname already loaded in the default ns is cross-ns REJECTED
  #   instead of returned - so every soname the CANN client stack
  #   lazily dlopens MUST be packed here: libai_fmk_tensor.so (facade's
  #   buffer handle fetch, T6) and libai_hdi_request_client.so (tensor
  #   buffer creation's HDI ION allocation path, T7 - the dlopen failed
  #   with the lib sitting in indirect/ AND already mapped in the
  #   default ns through core's dependency closure).
  $cannLibs = @(
    'libai_fmk_hcl_model_runtime.so',
    'libai_infra_log.so',
    'libsec_shared.z.so',
    'libhitrace_meter.so',
    'libbegetutil.z.so',
    'libhilog.so',
    'libhitracechain.so',
    'libconfigpolicy_util.z.so',
    'libsystemparam.z.so',
    'libhilog_inner.so',
    'libhilog_encode.so',
    'libsandboxlog.so',
    'libcjson.z.so',
    'libclang_rt.ubsan_minimal.so',
    'libc++.so',
    'libai_fmk_tensor.so',
    'libai_infra_client.so',
    'libai_infra_dma_memory.so',
    'libai_infra_memory_manager_client.so',
    'libai_infra_rpc_client.so',
    'libai_fmk_tensor_cache_status_manager.so',
    'libai_hdi_request_client.so',
    'libdmabufheap.z.so',
    'libaccesstoken_compat_sdk.z.so',
    'libipc_single.z.so',
    'libbacktrace_local.so',
    'libfaultloggerd.z.so',
    'libunwinder.z.so',
    'libhisysevent.z.so',
    'libffrt.so',
    'libutils.z.so',
    'libdfx_util.z.so',
    'libdfx_procinfo.z.so',
    'liblzma.z.so',
    'libsamgr_proxy.z.so',
    'libipc_common.z.so',
    'libselinux.z.so',
    'libpcre2.z.so'
  )
  $cannInjected = 0
  foreach ($cannLib in $cannLibs) {
    $cannSrc = "$repo\src-tauri\libs\ohos\$targetAbi\$cannLib"
    if (Test-Path $cannSrc) {
      $old = $zip.GetEntry("libs/$targetAbi/$cannLib")
      if ($old) { $old.Delete() }
      [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $zip, $cannSrc, "libs/$targetAbi/$cannLib",
        [IO.Compression.CompressionLevel]::Optimal) | Out-Null
      Write-Host "CANN lib injected into HAP libs/$targetAbi/: $cannLib"
      $cannInjected++
    }
  }
  # BUG-2026-12-01-01: the silent skip meant an NPU device could receive a HAP
  # with no CANN runtime and zero warning. Always summarize; a release build
  # (AGC submission / hand-off) must not silently lose the NPU path.
  if ($cannInjected -lt $cannLibs.Count) {
    $cannMsg = "CANN injection: $cannInjected/$($cannLibs.Count) libs present under src-tauri\libs\ohos\$targetAbi (missing $($cannLibs.Count - $cannInjected))"
    if ($Release) { Fail "$cannMsg - release builds require the full CANN set (see docs/porting/HARMONYOS_PORTING.md NPU provisioning)" }
    Write-Host "!! $cannMsg - NPU path degrades to ORT at runtime" -ForegroundColor Yellow
  }
  else {
    Write-Host "CANN injection: $cannInjected/$($cannLibs.Count) libs OK"
  }

  # ---------- 3.6 bundled AI models (release only; debug ships none) ----------
  # Dual-path model loading (ai_processing.rs ModelSource): the app reads
  # models straight from the HAP's resources/rawfile/models/ zip entries at
  # runtime (central-directory lookup, commit_from_memory) - no extraction,
  # no copy into the app-data models dir. Anything not bundled here simply
  # downloads on first use, so a partial bundle degrades gracefully.
  # Debug builds deliberately bundle NOTHING: every model then loads via the
  # download/sideload path (app-data models dir), which keeps dev iteration
  # fast and dev HAPs small.
  # Bundled models are DEFLATED (2026-11-30, measured: 681.1 -> 536.2 MB, -21.3%;
  # lama_fp32w.om alone -41%). The old NoCompression note ("keeps a future
  # mmap/getRawFd load open") described a reader path that never shipped -
  # read_bundled_model loads bytes into memory either way, and the zip reader
  # inflates transparently. First use of a feature pays a one-off inflate
  # (~1-2 s for the largest model on a phone CPU).
  $releaseModels = @(
    'sam_vit_b_01ec64_encoder.onnx',         # 100.3 MB  Subject masking (SAM)
    'sam_vit_b_01ec64_decoder.onnx',         #   8.8 MB
    'efficientsam3_ev_m_image_encoder.onnx', #  85.4 MB  Sky/Text/Face masking (EfficientSAM3)
    'efficientsam3_ev_m_decoder.onnx',       # 129.9 MB
    'efficientsam3_sky_prompt.bin',          #  16.4 KB
    'efficientsam3_face_prompt.bin',         #  16.4 KB
    'efficientsam3_ev_m_pos_2.bin',          #   5.3 MB  ESAM3 pos_2 constant for the .om encoder (OMG folds it away)
    'mediapipe_face_landmarks.onnx',         #   4.9 MB  Face masking helpers
    'mediapipe_selfie_multiclass.onnx',      #  16.5 MB
    'depth_anything_v2_vits.onnx',           #  99.4 MB  Depth masking
    'clip_text_proj_w.bin',                  #   1.0 MB  CLIP text /text_projection weight (host-side, NPU text .om path)
    'efficientsam3_ev_m_decoder_geo.onnx',   #  32.5 MB  ESAM3 decoder geometry part: runs on the CPU (ORT) in front of the NPU transformer
    'birefnet_general_lite_lean.onnx'        # 215.0 MB  AI foreground mask, CPU path (no NPU chain on this SoC). Memory-lean rewrite of the pinned birefnet_general_lite.onnx (scripts/npu/birefnet/lean_deform_rewrite.py): same weights and result, 1.3 GB instead of 5 GB per inference, 2.8x faster on a Mate 80 (BUG-2026-12-30-P08)
  )
  # NPU artifacts (NPU execution paths wired: NIND denoise + LaMa quick erase,
  # §6.16/§6.34; RapidRes upscale .om added 2026-11-27 per the user's
  # "bundle the CANN models" request). All .om are per-SoC (kirinx90
  # lineage, verified on X90/XE90/GEM-W40); on other SoCs the IO contract
  # checks in models.rs reject the bundled copy and fall back to ORT - so a
  # wrong-SoC bundle degrades gracefully instead of crashing.
  # The .ms (MindSpore NNRT) entry was dropped from this list along with the
  # registry entry (d117f706): upstream 404, never bundled, and its fallback
  # rung is unreachable on CANN-capable SoCs.
  # LaMa fp16-weight `.om` is NOT bundled on purpose: it fails NPU runtime Init
  # (partition overflow — docs/npu/LAMA_CANN_NPU_ANALYSIS.md §4); fp32w is the only
  # device-proven variant for X90. `lama_xe90.om` is the 2026-12-26 full FFC
  # rewrite that runs entirely on the XE90 NPU (0.66 s at PerfMode 4 since
  # 2026-12-29, bit-identical output to the 0.84 s version); its
  # accuracy is below ORT and was accepted by the user
  # (docs/npu/LAMA_XE90_ACCURACY_ACCEPTANCE.md). `lama_x90.om` is the X90
  # variant of that graph (decoder ConvTranspose -> zero-insert MatMul + two
  # convs, reflect Pad -> selection MatMul / slice+concat, FFC width Concats ->
  # Transposes; scripts/npu/lama_npu/build_x90.sh): 0.90 s at PerfMode 4
  # against 5.08 s CPU, mask-region PSNR 56.9 dB against the fp32 reference;
  # fp32w stays only as the last X90 .om fallback.
  $releaseNpuModels = @(
    'nind_v2.om',                    #  59.2 MB  CANN/HIAI denoise (ai_denoise_backend=npu)
    'lama_fp32w.om',                 # 219.5 MB  CANN/HIAI LaMa quick erase — FFC-rewritten 768x768 (2026-12-25), X90 (rolls back to CPU there)
    'lama_xe90.om',                  # 218.0 MB  CANN/HIAI LaMa quick erase — full FFC rewrite + FFC width-Concat transposes, XE90 NPU only (0.66 s, scripts/npu/lama_npu/README.md)
    'lama_x90.om',                   # 234.2 MB  CANN/HIAI LaMa quick erase — X90 NPU variant (upsample/pad/FFC layout rewritten, 0.90 s at PerfMode 4)
    'shake_reduction_npu.om',        #  78.0 MB  CANN/HIAI Shake Reduction 384x384 — XE90 NPU only (encoder_level3 LayerNorms on the token-major 3-D view, 3.87 s); X90 stays on ORT (scripts/npu/shake_xe90/README.md)
    '2xBHI_small_span_rapidraw.om',  # CANN/HIAI RapidRes upscale — v4 weights (tile 544x544, docs/npu/RAPIDRES_NPU_FEASIBILITY.md)
    'depth_anything_v2_vits.om',     #  50.9 MB  CANN/HIAI DepthAnything V2 ViT-S (518x518, docs/npu/DEPTH_ANYTHING_CANN92.md)
    'efficientsam3_ev_m_image_encoder.om', #  42.8 MB  CANN/HIAI ESAM3 image encoder (1008x1008 → fpn_0/1/2, docs/npu/ESAM3_IMAGE_TEXT_CANN92.md)
    'efficientsam3_ev_m_text_encoder.om', # 160.7 MB  CANN/HIAI ESAM3 text encoder (int32 tokens [1,16], docs/npu/ESAM3_IMAGE_TEXT_CANN92.md §2)
    'mediapipe_selfie_multiclass.omc',   #  11.2 MB  CANN/HIAI selfie multiclass — X90 fast (15.8ms); XE90 rejects form-16 → next entry
    'mediapipe_selfie_multiclass.om',    #  16.5 MB  CANN/HIAI selfie multiclass — XE90 fast (13.9ms)
    'mediapipe_face_landmarks.omc',      #   4.0 MB  CANN/HIAI face landmarks — X90 fast (4.5ms); XE90 rejects form-16 → next entry
    'mediapipe_face_landmarks.om',       #   2.6 MB  CANN/HIAI face landmarks — XE90 fast (5.2ms)
    'clip_vision_om.om',                 # 351.6 MB  CANN/HIAI CLIP vision tower (X90 17.7 / XE90 17.8 ms)
    'clip_text_mi2.om',                  # 254.3 MB  CANN/HIAI CLIP text tower — mask-input rebuild + host pooling (round 9)
    'sam_vit_b_encoder.omc',                 # 203.1 MB  CANN/HIAI SAM ViT-b encoder — X90 single graph (2320 ms); XE90 rejects form-16 → chain below
    'sam_vit_b_chain_seg0_om.om',            # 30.6 MB  SAM ViT-b XE90 chain: window seg0 (u8 input)
    'sam_vit_b_chain_seg1_om.om',            # 16.9 MB  chain: window seg1
    'sam_vit_b_chain_seg3_om.om',            # 16.9 MB  chain: window seg3
    'sam_vit_b_chain_seg4_om.om',            # 16.9 MB  chain: window seg4
    'sam_vit_b_chain_seg6_om.om',            # 16.9 MB  chain: window seg6
    'sam_vit_b_chain_seg7_om.om',            # 16.9 MB  chain: window seg7
    'sam_vit_b_chain_seg9_om.om',            # 16.9 MB  chain: window seg9
    'sam_vit_b_chain_seg10_om.om',           # 16.9 MB  chain: window seg10
    'sam_vit_b_chain_blk2_chunk0_om.om',     # 5.7 MB   chain: global blk2 chunk0
    'sam_vit_b_chain_blk2_chunk1_om.om',     # 5.7 MB   chain: global blk2 chunk1
    'sam_vit_b_chain_blk2_chunk2_om.om',     # 5.7 MB   chain: global blk2 chunk2
    'sam_vit_b_chain_blk2_chunk3_om.om',     # 5.7 MB   chain: global blk2 chunk3
    'sam_vit_b_chain_blk2_post_om.om',       # 11.8 MB  chain: global blk2 post
    'sam_vit_b_chain_blk5_chunk0_om.om',     # 5.7 MB   chain: global blk5 chunk0
    'sam_vit_b_chain_blk5_chunk1_om.om',     # 5.7 MB   chain: global blk5 chunk1
    'sam_vit_b_chain_blk5_chunk2_om.om',     # 5.7 MB   chain: global blk5 chunk2
    'sam_vit_b_chain_blk5_chunk3_om.om',     # 5.7 MB   chain: global blk5 chunk3
    'sam_vit_b_chain_blk5_post_om.om',       # 11.8 MB  chain: global blk5 post
    'sam_vit_b_chain_blk8_chunk0_om.om',     # 5.7 MB   chain: global blk8 chunk0
    'sam_vit_b_chain_blk8_chunk1_om.om',     # 5.7 MB   chain: global blk8 chunk1
    'sam_vit_b_chain_blk8_chunk2_om.om',     # 5.7 MB   chain: global blk8 chunk2
    'sam_vit_b_chain_blk8_chunk3_om.om',     # 5.7 MB   chain: global blk8 chunk3
    'sam_vit_b_chain_blk8_post_om.om',       # 11.8 MB  chain: global blk8 post
    'sam_vit_b_chain_blk11_chunk0_om.om',    # 5.7 MB   chain: global blk11 chunk0
    'sam_vit_b_chain_blk11_chunk1_om.om',    # 5.7 MB   chain: global blk11 chunk1
    'sam_vit_b_chain_blk11_chunk2_om.om',    # 5.7 MB   chain: global blk11 chunk2
    'sam_vit_b_chain_blk11_chunk3_om.om',    # 5.7 MB   chain: global blk11 chunk3
    'sam_vit_b_chain_blk11_post_om.om',      # 11.8 MB  chain: global blk11 post
    'sam_vit_b_chain_seg12_om.om',           # 1.6 MB   chain: neck (embeddings out)
    'efficientsam3_ev_m_decoder_tf.omc',     # 79.3 MB  ESAM3 decoder transformer — X90 (pre-bias-fold build, 1.30 s vs 2.41 s CPU; the 2026-12-29 bias-Tile fold build returned empty sky/text masks and was reverted on 2026-12-30, BUG-E2E-001); XE90 rejects form-16 -> next entry
    'efficientsam3_ev_m_decoder_tf.om',      # 148.3 MB ESAM3 decoder transformer — XE90 (.om, FP32 weights; 3.49 s vs 4.2 s CPU)
    'osor_sdxl_encoder_x90.omc',             #  69.3 MB  OSOR-SDXL object-removal encoder — X90 only (.omc); fp32 graph + scalar x1 Mul after each InstanceNorm to defeat the OMG instancenorm_mul_add fusion bug (cos 0.999499, 1.15 s vs 11.8 s CPU; docs/npu/OBJECT_REMOVAL_OSOR.md §7.6)
    'osor_sdxl_decoder_x90.omc'              # 100.2 MB  OSOR-SDXL object-removal decoder — X90 only (.omc); same rewrite (cos 0.999949, 2.36 s vs 25.6 s CPU); the UNet stays on ORT
  )
  # NOT bundled on purpose: depth_anything_3_mono_large_q8.om (DepthAnything3,
  # 1.34 GB) — side-load it into <appdata>/models/ instead, see
  # docs/npu/DEPTH_ANYTHING3_CANN92.md §7. (A bundled copy is honoured if added.)
  $modelsDir = if ($ModelsDir) { $ModelsDir } else { "$repo\src-tauri\libs\ohos\models" }
  if ($Release) {
    $bundled = 0
    foreach ($model in $releaseModels) {
      $modelSrc = Join-Path $modelsDir $model
      if (Test-Path $modelSrc) {
        $old = $zip.GetEntry("resources/rawfile/models/$model")
        if ($old) { $old.Delete() }
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
          $zip, $modelSrc, "resources/rawfile/models/$model",
          [IO.Compression.CompressionLevel]::Optimal) | Out-Null
        $bundled++
        Write-Host "model bundled into HAP rawfile: $model"
      } else {
        Write-Host "!! WARNING: release model missing (will download at runtime): $modelSrc" -ForegroundColor Yellow
      }
    }
    Write-Host "bundled $bundled/$($releaseModels.Count) high-frequency models into resources/rawfile/models/ (~445 MB raw)"
    $npuBundled = 0
    foreach ($model in $releaseNpuModels) {
      $modelSrc = Join-Path $modelsDir $model
      if (Test-Path $modelSrc) {
        $old = $zip.GetEntry("resources/rawfile/models/$model")
        if ($old) { $old.Delete() }
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
          $zip, $modelSrc, "resources/rawfile/models/$model",
          [IO.Compression.CompressionLevel]::Optimal) | Out-Null
        $npuBundled++
        Write-Host "NPU model bundled into HAP rawfile: $model"
      } elseif ($AllowMissingNpuModels) {
        Write-Host "!! WARNING: NPU model missing (that feature needs a side-loaded file or runs on CPU): $modelSrc" -ForegroundColor Yellow
      } else {
        Fail "NPU model missing: $modelSrc - the NPU models have no download URL, so this release would silently run that feature on CPU (pass -AllowMissingNpuModels to allow it)"
      }
    }
    Write-Host "bundled $npuBundled/$($releaseNpuModels.Count) NPU models into resources/rawfile/models/"
    # The bundled files must be exactly the validated ones: compare size and
    # SHA-256 with the tracked manifest (scripts\npu-models.manifest.json).
    if (-not $AllowUnverifiedNpuModels) {
      & "$repo\scripts\npu-models-manifest.ps1" -ModelsDir $modelsDir
      if ($LASTEXITCODE -ne 0) {
        Fail "bundled models differ from scripts\npu-models.manifest.json - re-validate the changed model on X90 and XE90, regenerate the manifest (scripts\npu-models-manifest.ps1 -Write) and commit it, or pass -AllowUnverifiedNpuModels"
      }
    }
  } else {
    # Deterministic guarantee for dev HAPs: purge any stale injected models
    # (only relevant when reusing a HAP from a previous release run via -SkipBuild).
    $stale = @($zip.Entries | Where-Object { $_.FullName -like 'resources/rawfile/models/*' })
    if ($stale) {
      $stale | ForEach-Object { $_.Delete() }
      Write-Host "debug build: purged $($stale.Count) stale rawfile model entries (models load via download/sideload)"
    } else {
      Write-Host "debug build: no models bundled (download/sideload path)"
    }
  }
} finally { $zip.Dispose() }

# ---------- 4. report artifact ----------
# FileInfo caches attributes from capture time (line ~250, before the zip
# rewrite); without Refresh() the size report shows the pre-injection length
# (observed 2026-11-26: reported 366.1 MB for a 860.3 MB release HAP).
$hap.Refresh()
Write-Host "HAP: $($hap.FullName)"
Write-Host ("size: {0:N1} MB   built: {1}" -f ($hap.Length/1MB), $hap.LastWriteTime)
exit 0
