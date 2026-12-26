# Symbolize the liblightraw.so frames of an OHOS cppcrash log.
# usage: powershell -File symbolize_ohos_crash.ps1 <crash.log> [-Lib <liblightraw.so>] [-Top 16]
# The library must be the unstripped build of the installed app. Build one with
#   $env:CARGO_PROFILE_RELEASE_STRIP = 'false'; scripts\build-ohos.ps1 -Release -SkipOrtBuild
# (the HAP then carries the unstripped library; sign it with .csr\sign-injected-hap.ps1).
# llvm-symbolizer resolves most Rust frames only partially, so this script also
# prints the nearest preceding symbol of every frame.
param(
    [Parameter(Mandatory = $true)][string]$CrashLog,
    [string]$Lib = 'C:\workspace\LightRaw\src-tauri\target\aarch64-unknown-linux-ohos\release\liblightraw.so',
    [int]$Top = 16
)
$bin = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native\llvm\bin"
$lines = [IO.File]::ReadAllLines($CrashLog, [Text.Encoding]::UTF8)
$start = ($lines | Select-String -Pattern '^Fault thread info' | Select-Object -First 1).LineNumber
if (-not $start) { throw "no 'Fault thread info' in $CrashLog" }
$reason = ($lines | Select-String -Pattern '^Reason:' | Select-Object -First 1).Line
$reason
$frames = @()
for ($i = $start; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^#(\d+) pc ([0-9a-f]+) (\S+)') {
        $frames += [pscustomobject]@{ No = [int]$Matches[1]; Pc = $Matches[2]; Module = $Matches[3] }
    } elseif ($frames.Count -gt 0 -and $lines[$i] -match '^Tid:') { break }
}
$symbols = $null
$needSymbols = @($frames | Where-Object { $_.Module -match 'liblightraw\.so' }).Count -gt 0
if ($needSymbols) {
    $symbols = & "$bin\llvm-nm.exe" -n --defined-only $Lib 2>$null | Where-Object { $_ -match '^[0-9a-f]{16} [TtWw] ' } |
        ForEach-Object { [pscustomobject]@{ Addr = [Convert]::ToInt64($_.Substring(0, 16), 16); Name = $_.Substring(19) } }
}
foreach ($f in $frames | Select-Object -First $Top) {
    $text = "#{0:d2} {1} {2}" -f $f.No, $f.Pc, ($f.Module -replace '\(.*', '')
    if ($f.Module -match 'liblightraw\.so') {
        $v = [Convert]::ToInt64($f.Pc, 16)
        $best = $symbols | Where-Object { $_.Addr -le $v } | Select-Object -Last 1
        if ($best) { $text += "  +0x{0:x}  {1}" -f ($v - $best.Addr), $best.Name }
    }
    $text
}
