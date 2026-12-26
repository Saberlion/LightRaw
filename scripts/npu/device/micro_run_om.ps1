# Run a directory of micro models (.om + <name>.in<k>.bin + <name>.gold<k>.bin) on
# a device and compare every output with its gold (cosine over finite entries).
# usage: powershell -File micro_run_om.ps1 -WslDir /home/w/cann92/work/skmicro [-Target <id>] [-Ext om|omc]
#   -Ext omc (X90 form-16 container) instead of om (XE90) for the models to run.
param([string]$WslDir = '/home/w/cann92/work/skmicro', [string]$Target = '7QB0126509000017', [string]$Dev = '/data/local/tmp/micro', [string]$Ext = 'om')
$repo = 'C:\workspace\LightRaw'
$stage = "$repo\tmp-npu\microstage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
    wsl -d Ubuntu-24.04 -- bash -lc "rm -f $WslDir/*.dev*.bin; cp $WslDir/*.$Ext $WslDir/*.in*.bin $WslDir/*.gold*.bin /mnt/c/workspace/LightRaw/tmp-npu/microstage/ 2>/dev/null" 2>$null
hdc -t $Target shell "rm -rf $Dev; mkdir -p $Dev" 2>$null | Out-Null
$files = @(Get-ChildItem $stage -File) + @(Get-Item "$repo\tmp-npu\devbin\om_run_perf")
foreach ($f in $files) { hdc -t $Target file send $f.FullName "$Dev/$($f.Name)" 2>$null | Out-Null }
hdc -t $Target shell "cd $Dev && chmod 755 om_run_perf" 2>$null | Out-Null
    $models = Get-ChildItem $stage -Filter "*.$Ext" | Sort-Object Name
foreach ($m in $models) {
    $name = $m.BaseName
    $ins = @(Get-ChildItem $stage -Filter "$name.in*.bin" | Sort-Object { [int]($_.BaseName -replace '.*\.in', '') })
    $gold = @(Get-ChildItem $stage -Filter "$name.gold*.bin" | Sort-Object { [int]($_.BaseName -replace '.*\.gold', '') })
    $argList = ($ins | ForEach-Object { $_.Name }) -join ' '
    $o = hdc -t $Target shell "cd $Dev && export LD_LIBRARY_PATH=$Dev && hilog -r >/dev/null 2>&1; ./om_run_perf $($m.Name) out_$name $argList; hilog -x 2>/dev/null | grep -E 'om_run_perf' > hilog_$name.txt" 2>&1 | ForEach-Object { "$_" }
    $run = ($o | Where-Object { $_ -match 'Run =' }) -join ' '
    if (-not $run) { $run = 'no Run line: ' + (($o | Where-Object { $_ -notmatch 'Unable to open' } | Select-Object -Last 2) -join ' ') }
    "$name : $run"
    $flag = hdc -t $Target shell "cd $Dev && (grep -qiE 'rollback to CPU' hilog_$name.txt && echo 'ROLLBACK') ; grep -E 'succ\[0\]' hilog_$name.txt | sed -E 's/.*type=([A-Za-z0-9]*)\].*/\1/' | sort | uniq -c | sort -rn | tr '\n' ' '" 2>&1 | ForEach-Object { "$_" }
    if (($flag -join ' ').Trim()) { "   device log: $(($flag -join ' ').Trim())" }
    $k = 0
    foreach ($g in $gold) { hdc -t $Target file recv "$Dev/out_$name.$k.bin" "$stage\$name.dev$k.bin" 2>$null | Out-Null; $k++ }
}
wsl -d Ubuntu-24.04 -- bash -lc "cp /mnt/c/workspace/LightRaw/tmp-npu/microstage/*.dev*.bin $WslDir/ 2>/dev/null" 2>$null
$py = @'
import os, sys, glob, numpy as np
d = sys.argv[1]
ext = sys.argv[2] if len(sys.argv) > 2 else "om"
for om in sorted(glob.glob(os.path.join(d, "*." + ext))):
    name = os.path.basename(om)[:-(len(ext) + 1)]
    golds = sorted(glob.glob(os.path.join(d, name + ".gold*.bin")), key=lambda p: int(p.rsplit(".gold", 1)[1].split(".")[0]))
    for k, g in enumerate(golds):
        dev = os.path.join(d, "%s.dev%d.bin" % (name, k))
        if not os.path.exists(dev):
            print("   %s output %d: device file missing" % (name, k)); continue
        a, b = np.fromfile(g, np.float32), np.fromfile(dev, np.float32)
        if a.size != b.size:
            print("   %s output %d: size gold %d device %d" % (name, k, a.size, b.size)); continue
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        ok = np.isfinite(a64) & np.isfinite(b64)
        print("   %-8s out %d: cos %.6f  maxdiff %.4f  mean|d| %.5f  gold[%.2f..%.2f] dev[%.2f..%.2f]  nonfinite %d" % (
            name, k, float(a64[ok] @ b64[ok] / (np.linalg.norm(a64[ok]) * np.linalg.norm(b64[ok]) + 1e-30)), float(np.abs(a64[ok] - b64[ok]).max()),
            float(np.abs(a64[ok] - b64[ok]).mean()), a64.min(), a64.max(), b64.min(), b64.max(), int((~np.isfinite(b64)).sum())))
'@
$pyfile = "$repo\tmp-npu\micro_cmp_om.py"
[IO.File]::WriteAllText($pyfile, $py.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
$pyfileWsl = (wsl -d Ubuntu-24.04 -- wslpath -a "$pyfile" 2>$null | Select-Object -First 1)
    $c = wsl -d Ubuntu-24.04 -- /home/w/cann92/venv310/bin/python $pyfileWsl $WslDir $Ext 2>&1 | ForEach-Object { "$_" }
$c | Where-Object { $_ -notmatch 'localhost|NAT|WSL|^\s*$|^w s l' }
