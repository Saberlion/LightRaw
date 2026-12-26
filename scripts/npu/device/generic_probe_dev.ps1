# Device half of a probe prepared by generic_probe.sh, then the comparison.
# usage: powershell -File generic_probe_dev.ps1 [-WslDir /home/w/cann92/work/gprobe] [-Target <id>]
param([string]$WslDir = '/home/w/cann92/work/gprobe', [string]$Target = '7QB0126509000017')
$repo = 'C:\workspace\LightRaw'
$D = '/data/local/tmp/gprobe'
$out = "$repo\tmp-npu\probeout"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null
$local = "$repo\tmp-npu\gprobe.om"
wsl -d Ubuntu-24.04 -- cp "$WslDir/probe.om" /mnt/c/workspace/LightRaw/tmp-npu/gprobe.om 2>$null
hdc -t $Target shell "mkdir -p $D && cd $D && rm -f probe.*.bin" 2>$null | Out-Null
foreach ($f in @($local, "$repo\tmp-npu\devbin\om_run_perf")) { hdc -t $Target file send $f "$D/$(Split-Path $f -Leaf)" 2>$null | Out-Null }
$nodes = @(wsl -d Ubuntu-24.04 -- cat "$WslDir/probe.nodes" 2>$null | Where-Object { $_.Trim() })
wsl -d Ubuntu-24.04 -- cp "$WslDir/input.bin" /mnt/c/workspace/LightRaw/tmp-npu/gprobe_input.bin 2>$null
hdc -t $Target file send "$repo\tmp-npu\gprobe_input.bin" "$D/input.bin" 2>$null | Out-Null
$rename = hdc -t $Target shell "cd $D && mv gprobe.om probe.om 2>/dev/null; chmod 755 om_run_perf; export LD_LIBRARY_PATH=$D && ./om_run_perf probe.om probe input.bin" 2>&1 | ForEach-Object { "$_" }
$rename | Where-Object { $_ -match 'Run =|failed|Signal|need' }
for ($i = 0; $i -lt $nodes.Count; $i++) { hdc -t $Target file recv "$D/probe.$i.bin" "$out\probe.$i.bin" 2>$null | Out-Null }
$c = wsl -d Ubuntu-24.04 -- bash -c "cp /mnt/c/workspace/LightRaw/tmp-npu/probeout/probe.*.bin $WslDir/ && bash /mnt/c/workspace/LightRaw/scripts/npu/device/probe_cmp.sh $WslDir" 2>&1 | ForEach-Object { "$_" }
$c | Where-Object { $_ -notmatch 'localhost|NAT|WSL|^\s*$|^w s l' }
