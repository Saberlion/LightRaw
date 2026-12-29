# Reliable per-kernel profile of one model on a device: zero inputs of the
# sizes om_contract reports, one run, then the profile file written by THIS run
# (the first file that appears after the run started; the newest file alone can
# be an earlier run's) is pulled and its kernel sequence printed.
# usage: prof_one.ps1 -Model <path.om> [-Target <id>] [-Tail 12]
param([string]$Model, [string]$Target = '7QB0126509000017', [int]$Tail = 12, [string]$Dev = '/data/local/tmp/prof1')
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$name = [IO.Path]::GetFileNameWithoutExtension($Model)
$ext = [IO.Path]::GetExtension($Model)   # .om or .omc
hdc -t $Target shell "rm -rf $Dev; mkdir -p $Dev/prof; rm -f /data/vendor/hiai/profiling/*.prof" 2>$null | Out-Null
foreach ($f in @($Model, "$repo\tmp-npu\devbin\om_run_perf_prof", "$repo\tmp-npu\devbin\om_contract")) {
  hdc -t $Target file send $f "$Dev/$([IO.Path]::GetFileName($f) -replace '_prof$','')" 2>&1 | Out-Null
}
hdc -t $Target shell "cd $Dev && chmod 755 om_run_perf om_contract" 2>$null | Out-Null
$sizes = @()
function ProfSet { @(hdc -t $Target shell "ls /data/vendor/hiai/profiling/ 2>/dev/null" 2>$null | Where-Object { $_ -match '\.prof' } | ForEach-Object { "$_" }) }
foreach ($line in (hdc -t $Target shell "cd $Dev && ./om_contract $name$ext" 2>&1)) {
  if ("$line" -match '^\s*IN\[\d+\].*bytes=(\d+)') { $sizes += [int64]$Matches[1] }
}
$files = @(); for ($i = 0; $i -lt $sizes.Count; $i++) { $files += "in$i.bin"; hdc -t $Target shell "dd if=/dev/zero of=$Dev/in$i.bin bs=$($sizes[$i]) count=1 2>/dev/null" 2>$null | Out-Null }
$before = ProfSet
$run = hdc -t $Target shell "cd $Dev && export LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64:$Dev; OM_PROFILE_DIR=$Dev/prof ./om_run_perf $name$ext out $($files -join ' ') 2>&1 | grep 'Run ='" 2>&1 | ForEach-Object { "$_" }
"$name : $run"
$new = @()
for ($try = 0; $try -lt 20 -and $new.Count -eq 0; $try++) {
  Start-Sleep -Seconds 1
  $new = @(ProfSet | Where-Object { $before -notcontains $_ })
}
if ($new.Count -eq 0) { "no new profile file (before: $($before.Count))"; exit 1 }
$prof = "/data/vendor/hiai/profiling/" + ($new | Select-Object -First 1)
$ms = [int64](([regex]::Match(($run -join ' '), '([0-9.]+)\s*ms')).Groups[1].Value)
$local = "$repo\tmp-npu\birefnet\prof_$name.prof"
hdc -t $Target file recv $prof $local 2>&1 | Out-Null
$py = "C:\Users\fxre\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
$all = & $py "$repo\scripts\npu\device\hiai_prof_seq.py" $local $ms 2>&1 | Where-Object { $_ -match '^\s*\d+\s+[0-9.]+ ms' }
"kernels: $($all.Count); run $ms ms"
$all | Select-Object -Last $Tail | ForEach-Object { $s="$_"; if ($s.Length -gt 90) { $s.Substring(0,90) } else { $s } }
