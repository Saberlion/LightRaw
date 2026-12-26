# Device half of an intermediate-tensor probe for a single-input model.
# The WSL side (omg_probe_om.sh + probe_ref2.py) prepared /home/w/cann92/work/probe:
# probe.om, probe.nodes (one node per line) and ref.<i>.bin.
# usage: powershell -File probe_dev2.ps1 -Target <id> -Input <input.bin name in the WSL probe dir>
param([string]$Target = '7QB0126509000017', [string]$Input = 'input.bin')
$repo = 'C:\workspace\LightRaw'
$W = '/home/w/cann92/work/probe'
$D = '/data/local/tmp/probe'
$stage = "$repo\tmp-npu\probestage"
$out = "$repo\tmp-npu\probeout"
foreach ($p in $stage, $out) { if (Test-Path $p) { Remove-Item -Recurse -Force $p }; New-Item -ItemType Directory -Force $p | Out-Null }
wsl -d Ubuntu-24.04 -- bash -lc "cp $W/probe.om $W/probe.nodes $W/$Input /mnt/c/workspace/LightRaw/tmp-npu/probestage/" 2>$null
hdc -t $Target shell "mkdir -p $D" 2>$null | Out-Null
foreach ($f in 'probe.om', 'om_run_perf', $Input) { hdc -t $Target file send "$stage\$f" "$D/$f" 2>$null | Out-Null }
hdc -t $Target shell "cd $D && chmod 755 om_run_perf && export LD_LIBRARY_PATH=$D && ./om_run_perf probe.om probe $Input" 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match 'Run =|failed|Signal' }
$n = @(Get-Content "$stage\probe.nodes" | Where-Object { $_.Trim() }).Count
for ($i = 0; $i -lt $n; $i++) { hdc -t $Target file recv "$D/probe.$i.bin" "$out\probe.$i.bin" 2>$null | Out-Null }
wsl -d Ubuntu-24.04 -- bash -lc "cp /mnt/c/workspace/LightRaw/tmp-npu/probeout/probe.*.bin $W/ 2>/dev/null; /home/w/cann92/venv310/bin/python /mnt/c/workspace/LightRaw/scripts/npu/device/probe_cmp.py $W" 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match 'probe\[' }
