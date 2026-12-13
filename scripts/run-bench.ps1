# Run benchncnn / benchncnn_llm and record results (thermal steady-state control)
# Usage:
#   .\scripts\run-bench.ps1 -Tool benchncnn -GpuDevice -1 -Runs 3 -CoolTo 75
#   .\scripts\run-bench.ps1 -Tool benchncnn_llm -GpuDevice 0 -Runs 3 -CoolTo 75
param(
    [ValidateSet("benchncnn","benchncnn_llm")]
    [string]$Tool = "benchncnn",
    [int]$GpuDevice = -1,          # -1=CPU, 0=Vulkan GPU
    [int]$Runs = 3,                # loop count
    [int]$Threads = 16,            # num threads (CPU mode only)
    [int]$CoolTo = 75,             # start temperature limit (deg C), thermal steady-state control
    [int]$MaxWaitMin = 10          # cooldown wait limit (minutes)
)

$ErrorActionPreference = "Continue"

if ($GpuDevice -ge 0) {
    $benchDir = "D:\tools\ncnn-src\build-vulkan\benchmark"
} else {
    $benchDir = "D:\tools\ncnn-src\build-cpu\benchmark"
}
$exe = Join-Path $benchDir "$Tool.exe"
if (-not (Test-Path $exe)) { throw "missing $exe" }

function Get-GpuTemp {
    $out = & nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>$null
    if ($LASTEXITCODE -ne 0) { return -1 }
    return [int]($out | Select-Object -First 1)
}

# thermal steady-state: wait until GPU cools below CoolTo (skip for CPU runs)
if ($GpuDevice -ge 0) {
    $waited = 0
    while ((Get-GpuTemp) -gt $CoolTo) {
        if ($waited -ge $MaxWaitMin) { Write-Warning "cooldown timeout (now $(Get-GpuTemp)C), continue"; break }
        Start-Sleep -Seconds 15
        $waited += 0.25
    }
}

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$tag = if ($GpuDevice -ge 0) { "vulkan" } else { "cpu" }
$rawDir = "D:\caozuoxitong\ncnn-study\results\raw"
$rawFile = Join-Path $rawDir "$Tool-$tag-$stamp.txt"
$startTemp = if ($GpuDevice -ge 0) { Get-GpuTemp } else { -1 }

"# tool=$Tool gpu=$GpuDevice runs=$Runs threads=$Threads start_temp_c=$startTemp time=$stamp" | Out-File $rawFile -Encoding utf8
$output = & $exe $Runs $Threads 0 $GpuDevice 0 2>&1
$output | Out-File $rawFile -Append -Encoding utf8

# append to CSV (vision format: model, backend, min_ms, max_ms, avg_ms, start_temp_c, timestamp)
$csv = "D:\caozuoxitong\ncnn-study\results\benchmark.csv"
if (-not (Test-Path $csv)) {
    "model,backend,min_ms,max_ms,avg_ms,start_temp_c,timestamp" | Out-File $csv -Encoding utf8
}
# LLM format: model, backend, prefill_tps, decode_tps, start_temp_c, timestamp
$csvLlm = "D:\caozuoxitong\ncnn-study\results\benchmark-llm.csv"
if (-not (Test-Path $csvLlm)) {
    "model,backend,prefill_tps,decode_tps,start_temp_c,timestamp" | Out-File $csvLlm -Encoding utf8
}
$backend = if ($GpuDevice -ge 0) { "Vulkan" } else { "CPU" }
$llmRows = 0
foreach ($line in $output) {
    if ($line -match '^\s*(\S+)\s+min =\s*([\d.]+)\s+max =\s*([\d.]+)\s+avg =\s*([\d.]+)') {
        $row = "{0},{1},{2},{3},{4},{5},{6}" -f $Matches[1], $backend, $Matches[2], $Matches[3], $Matches[4], $startTemp, $stamp
        $row | Out-File $csv -Append -Encoding utf8
    }
    elseif ($line -match '^\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s*$') {
        $row = "{0},{1},{2},{3},{4},{5}" -f $Matches[1], $backend, $Matches[2], $Matches[3], $startTemp, $stamp
        $row | Out-File $csvLlm -Append -Encoding utf8
        $llmRows++
    }
}
Write-Host "done: $rawFile ; CSV appended (llm rows: $llmRows)"
