# Release-artifact hygiene check for the built HAP (AGENTS.md "release
# artifact must not contain debug build output"): no ets/sourceMaps.map, the
# Rust library is the release one, and no packed .so carries DWARF/symtab.
# usage: powershell -File check_hap.ps1 [-Hap <path>]
param([string]$Hap = 'C:\workspace\LightRaw\src-tauri\gen\ohos\entry\build\default\outputs\default\entry-default-release-signed.hap')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($Hap)
try {
  "HAP: {0:N1} MB, {1} entries" -f ((Get-Item $Hap).Length / 1MB), $zip.Entries.Count
  $bad = @($zip.Entries | Where-Object { $_.FullName -match 'sourceMaps\.map$|\.map$' })
  "source map entries: $($bad.Count)"
  $so = @($zip.Entries | Where-Object { $_.FullName -like '*.so' })
  "native libraries: $($so.Count), total {0:N1} MB" -f (($so | Measure-Object Length -Sum).Sum / 1MB)
  $tmp = Join-Path $env:TEMP ('hapcheck_' + [guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory -Force $tmp | Out-Null
  $big = $so | Sort-Object Length -Descending | Select-Object -First 8
  foreach ($e in $big) {
    $dst = Join-Path $tmp ([IO.Path]::GetFileName($e.FullName))
    [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
    $sections = (& "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native\llvm\bin\llvm-readelf.exe" -S $dst 2>$null) -join "`n"
    $debug = ([regex]::Matches($sections, '\.debug_|\.symtab|\.zdebug_')).Count
    "{0,-44} {1,8:N1} MB  debug/symtab sections: {2}" -f $e.FullName, ($e.Length / 1MB), $debug
  }
  $models = @($zip.Entries | Where-Object { $_.FullName -like 'resources/rawfile/models/*' })
  "bundled model files: $($models.Count), {0:N1} MB (compressed)" -f (($models | Measure-Object CompressedLength -Sum).Sum / 1MB)
  Remove-Item -Recurse -Force $tmp
} finally { $zip.Dispose() }
