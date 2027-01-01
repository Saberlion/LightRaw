# Standalone on-phone deployment: run an adapted .om/.omc via executable (no HAP).
# Pushes the model + om_run_perf/om_contract to a persistent device dir, feeds inputs
# (real .bin files if given, else zeros sized from the model contract), runs N times and
# reports timing. The model stays on the device for repeated runs.
# usage: run_standalone.ps1 -Model <path.om> [-Target <id>] [-Inputs a.bin,b.bin] [-Runs 2] [-PullOut]
param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Target = '62U0125625000003',
    [string]$Dev = '/data/local/tmp/lightraw-npu',
    [string[]]$Inputs = @(),
    [int]$Runs = 2,
    [switch]$PullOut
)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$name = [IO.Path]::GetFileName($Model)
$stem = [IO.Path]::GetFileNameWithoutExtension($Model)
$devbin = "$repo\tmp-npu\devbin"

# 1. persistent dir + push model and runners
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
foreach ($f in @($Model, "$devbin\om_run_perf", "$devbin\om_contract")) {
    hdc -t $Target file send $f "$Dev/$([IO.Path]::GetFileName($f))" 2>&1 | Out-Null
}
hdc -t $Target shell "cd $Dev && chmod 755 om_run_perf om_contract" 2>$null | Out-Null

# 2. input sizes from the contract (topological first-use order)
$sizes = @()
foreach ($line in (hdc -t $Target shell "cd $Dev && ./om_contract $name" 2>&1)) {
    if ("$line" -match '^\s*IN\[\d+\].*bytes=(\d+)') { $sizes += [int64]$Matches[1] }
}
if ($sizes.Count -eq 0) { "no contract inputs read for $name (restore failed?)"; exit 1 }

# 3. inputs: real files or zeros
$files = @()
if ($Inputs.Count -gt 0) {
    if ($Inputs.Count -ne $sizes.Count) { "need $($sizes.Count) inputs, got $($Inputs.Count)"; exit 1 }
    for ($i = 0; $i -lt $Inputs.Count; $i++) {
        $leaf = "in$i.bin"
        hdc -t $Target file send $Inputs[$i] "$Dev/$leaf" 2>&1 | Out-Null
        $files += $leaf
    }
} else {
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $leaf = "in$i.bin"
        hdc -t $Target shell "dd if=/dev/zero of=$Dev/$leaf bs=$($sizes[$i]) count=1 2>/dev/null" 2>$null | Out-Null
        $files += $leaf
    }
}

# 4. run N times
$lib = "export LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64:$Dev"
"=== $name on $Target ($($sizes.Count) inputs, $Runs runs):"
for ($r = 1; $r -le $Runs; $r++) {
    $out = hdc -t $Target shell "cd $Dev; $lib; ./om_run_perf $name out $($files -join ' ') 2>&1 | grep -E 'Run =|failed|init'" 2>&1
    "run ${r}: $($out -join ' ')"
}

# 5. optionally pull outputs
if ($PullOut) {
    $local = "$repo\tmp-npu\standalone_out"
    New-Item -ItemType Directory -Force -Path $local | Out-Null
    $outs = hdc -t $Target shell "cd $Dev && ls out.*.bin 2>/dev/null" 2>$null
    foreach ($o in $outs) {
        $o = "$o".Trim()
        if ($o) { hdc -t $Target file recv "$Dev/$o" "$local\$stem.$o" 2>&1 | Out-Null; "pulled $o -> tmp-npu\standalone_out\$stem.$o" }
    }
}
