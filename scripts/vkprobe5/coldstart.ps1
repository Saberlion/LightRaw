# Cold-start validation loop for RapidRAW on an OHOS device.
# Each round: force-stop, clear the backend "attempt" marker, start the app, wait,
# then report: process alive, last app.log "Using GPU adapter" line (must say Vulkan),
# whether the "context created" line follows it (a crash at device creation stops right at
# the adapter line), whether the backend attempt marker is still present (it is only
# cleared by fallback::gpu_started(), i.e. once the first image builds a GpuProcessor, so
# it is informational for an idle launch), and how many new cppcrash faultlogs appeared.
# usage: pwsh -File coldstart.ps1 -Serial 3QC0124C03000184 [-Rounds 6] [-SettleSec 12]
param(
  [Parameter(Mandatory = $true)][string]$Serial,
  [int]$Rounds = 6,
  [int]$SettleSec = 12,
  [string]$Bundle = 'io.github.CyberTimon.RapidRAW'
)
$ErrorActionPreference = 'Continue'
$hdc = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\toolchains\hdc.exe"
$applog = "/data/app/el2/100/base/$Bundle/files/logs/app.log"
$attempt = "/data/app/el2/100/base/$Bundle/files/appdata/gpu_backend_attempt.json"
$skip = "/data/app/el2/100/base/$Bundle/files/appdata/skip_gpu_init"

$marker = & $hdc -t $Serial shell "ls $skip 2>/dev/null"
if ($marker) { Write-Output "WARNING: skip_gpu_init marker is present - GPU init will be skipped" }

$ok = 0
for ($i = 1; $i -le $Rounds; $i++) {
  $faultsBefore = (& $hdc -t $Serial shell 'ls /data/log/faultlog/temp 2>/dev/null | grep -c cppcrash') -join ''
  & $hdc -t $Serial shell "aa force-stop $Bundle" | Out-Null
  Start-Sleep -Seconds 1
  & $hdc -t $Serial shell "rm -f $attempt"
  & $hdc -t $Serial shell "aa start -a EntryAbility -b $Bundle" | Out-Null
  Start-Sleep -Seconds $SettleSec
  $alive = (& $hdc -t $Serial shell "pidof $Bundle") -join ''
  $faultsAfter = (& $hdc -t $Serial shell 'ls /data/log/faultlog/temp 2>/dev/null | grep -c cppcrash') -join ''
  $newFaults = [int]$faultsAfter - [int]$faultsBefore
  $attemptLeft = (& $hdc -t $Serial shell "ls $attempt 2>/dev/null") -join ''
  $log = (& $hdc -t $Serial shell "cat $applog 2>/dev/null") -join "`n"
  $start = $log.LastIndexOf('Logger initialized')
  if ($start -ge 0) { $log = $log.Substring($start) }
  $lines = $log -split "`n"
  $adapterIdx = -1
  for ($k = $lines.Count - 1; $k -ge 0; $k--) { if ($lines[$k] -match 'Using GPU adapter') { $adapterIdx = $k; break } }
  $adapter = if ($adapterIdx -ge 0) { $lines[$adapterIdx] -replace '^\S+ \S+ \[\w+\] ', '' } else { '<no adapter line>' }
  $after = if ($adapterIdx -ge 0) { $lines.Count - 1 - $adapterIdx } else { 0 }
  $vulkan = $adapter -match '\(Vulkan'
  $contextCreated = $log -match '\[deferred-gpu-init\].*context created'
  $good = $alive -and $vulkan -and $contextCreated -and ($newFaults -eq 0)
  if ($good) { $ok++ }
  Write-Output ("round {0,2}: {1}  pid={2} vulkan={3} contextCreated={4} logLinesAfterAdapter={5} attemptMarker={6} newFaultlogs={7}" -f `
      $i, $(if ($good) { 'OK  ' } else { 'FAIL' }), $(if ($alive) { $alive } else { 'dead' }), $vulkan, $contextCreated, $after, `
      $(if ($attemptLeft) { 'still-present' } else { 'cleared' }), $newFaults)
  Write-Output "          $adapter"
}
Write-Output ("SUMMARY {0}/{1} clean cold starts" -f $ok, $Rounds)
