# patch-ohos-webview-zoom.ps1 -- disable ArkWeb's built-in page pinch-zoom.
#
# The editor implements its own image pinch-zoom/pan in React pointer handlers.
# ArkWeb's Web component defaults to zoomAccess(true), so a two-finger pinch over
# the analysis/waveform panel also zooms the whole WebView page: element bounds
# shift, the layout is no longer fitted to the window, and ArkWeb reports
# "ResizeObserver loop completed with undelivered notifications". The viewport
# meta's user-scalable=no is not sufficient on OHOS.
#
# The Web component is created by the @ohos-rs/ability ArkTS package (the Rust
# side cannot set WebAttribute flags). Patch the installed package before hvigor
# compiles it; the edit is idempotent so it can run on every build. Do not edit
# the generated gen/ohos/oh_modules copy by hand -- this script owns the patch.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$packageRoot = Join-Path $repo 'src-tauri\gen\ohos\oh_modules\.ohpm'

$files = @(Get-ChildItem -Path $packageRoot -Directory -Filter '@ohos-rs+ability@*' -ErrorAction SilentlyContinue |
  ForEach-Object {
    Join-Path $_.FullName 'oh_modules\@ohos-rs\ability\src\main\ets\webview\DefaultWebview.ets'
  } |
  Where-Object { Test-Path $_ })

if ($files.Count -eq 0) {
  # A fresh `tauri ohos init` may not have installed ohpm dependencies yet. The
  # build itself will fail without them, so don't mask that here.
  Write-Host '!! @ohos-rs/ability DefaultWebview.ets not found; OHOS pinch-zoom patch skipped'
  exit 0
}

foreach ($file in $files) {
  $text = [System.IO.File]::ReadAllText($file)
  $newline = if ($text.Contains("`r`n")) { "`r`n" } else { "`n" }

  # --- 1. page pinch-zoom off -------------------------------------------
  if ($text.Contains('.zoomAccess(false)')) {
    Write-Host "OHOS WebView pinch-zoom already disabled: $file"
  } else {
    $needle = '.javaScriptAccess(data?.javascriptEnable)'
    if (-not $text.Contains($needle)) {
      throw "Unexpected @ohos-rs/ability Web builder (missing '$needle'): $file"
    }
    $text = $text.Replace($needle, $needle + $newline + '    .zoomAccess(false)')
    [System.IO.File]::WriteAllText($file, $text, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Patched OHOS WebView pinch-zoom off: $file"
  }

  # An earlier revision of this script also injected a theme-surface block
  # here. Remove any leftover copy so the package matches this script.
  $text = [regex]::Replace($text, 'import \{ (common, )?ConfigurationConstant \} from "@kit\.AbilityKit";\r?\n', '')
  $blockStart = $text.IndexOf('    // LightRaw build patch (scripts/patch-ohos-webview-zoom.ps1): the window is')
  $buildAnchor = '    const node: BuilderNode<WebviewNodeData[]> = new BuilderNode(this.uiContext!);'
  $anchorIndex = $text.IndexOf($buildAnchor)
  if ($blockStart -ge 0 -and $anchorIndex -gt $blockStart) {
    $text = $text.Substring(0, $blockStart) + $text.Substring($anchorIndex)
  }
  [System.IO.File]::WriteAllText($file, $text, (New-Object System.Text.UTF8Encoding($false)))
}
