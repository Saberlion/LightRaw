# Build vkprobe5 with the OHOS NDK clang, push it to the device and run every mode a
# few times, reporting which runs survived.
# usage: pwsh -File run.ps1 -Serial 3QC0124C03000184 -Runs <mode>;<mode>;... [-Repeat 3] [-NoBuild]
param(
  [Parameter(Mandatory = $true)][string]$Serial,
  [string]$Runs = 'exact;plain;first+plain;first+pnext_null_ptrs;first+pnext_dangling_flags;first+exact',
  [int]$Repeat = 3,
  [switch]$NoBuild,
  [string]$Env = ''
)
$ErrorActionPreference = 'Continue'
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$hdc = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\toolchains\hdc.exe"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$bin = "$dir\vkprobe5"
$remote = '/data/local/tmp/vkprobe5'
$envp = "LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64 $Env"

if (-not $NoBuild) {
  & "$ndk\llvm\bin\clang.exe" --target=aarch64-linux-ohos --sysroot="$ndk\sysroot" -O1 -g -o $bin "$dir\vkprobe5.c" -ldl
  if ($LASTEXITCODE -ne 0) { throw "clang failed ($LASTEXITCODE)" }
  Write-Output "built $bin ($((Get-Item $bin).Length) bytes)"
  & $hdc -t $Serial shell "rm -f $remote"
  & $hdc -t $Serial file send $bin $remote | Out-Null
  & $hdc -t $Serial shell "chmod 755 $remote"
}

foreach ($mode in $Runs.Split(';')) {
  if (-not $mode) { continue }
  $survived = 0; $last = ''
  for ($i = 1; $i -le $Repeat; $i++) {
    $out = (& $hdc -t $Serial shell "$envp $remote '$mode' 2>&1") -join "`n"
    if ($out -match '\] DONE') { $survived++ }
    else { $last = (($out -split "`n" | Where-Object { $_ } | Select-Object -Last 1)) }
  }
  Write-Output ("{0,-52} survived={1}/{2}  {3}" -f $mode, $survived, $Repeat, $last)
}
