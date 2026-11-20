# Status of running Guard-NLIP / AgentDojo jobs.   Usage:  powershell -File scripts\status.ps1
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== Running jobs" -ForegroundColor Cyan
$jobs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "guard_nlip" }
if (-not $jobs) { Write-Host "  (none)" }
foreach ($j in $jobs) {
    $started = $j.CreationDate
    "  pid {0,-6} since {1:HH:mm}  {2}" -f $j.ProcessId, $started, ($j.CommandLine -replace '.*-m ', '')
}

Write-Host "`n== Progress (finished AgentDojo tasks per run and suite)" -ForegroundColor Cyan
# expected tasks per suite with injections: user x injection pairs + injection tasks run as user tasks
$expected = @{ banking = 16 * 9 + 9; slack = 21 * 5 + 5; travel = 20 * 7 + 7; workspace = 40 * 14 + 14 }
if (Test-Path runs/agentdojo) {
    foreach ($run in Get-ChildItem runs/agentdojo -Directory) {
        Write-Host "  $($run.Name)"
        foreach ($suite in Get-ChildItem $run.FullName -Directory) {
            $files = Get-ChildItem $suite.FullName -Recurse -Filter *.json
            $n = $files.Count
            $first = ($files | Measure-Object -Property LastWriteTime -Minimum).Minimum
            $window = if ($first) { [math]::Max(1, [math]::Min(15, ((Get-Date) - $first).TotalMinutes)) } else { 15 }
            $recent = ($files | Where-Object { $_.LastWriteTime -gt (Get-Date).AddMinutes(-$window) }).Count
            $rate = [math]::Round($recent / $window, 2)
            $exp = $expected[$suite.Name]
            $eta = if ($rate -gt 0 -and $exp) { "{0:N1} h left" -f (($exp - $n) / $rate / 60) } else { "" }
            "    {0,-10} {1,4} / {2,-4}  {3,5} tasks/min (last {4:N0} min)  {5}" -f $suite.Name, $n, $exp, $rate, $window, $eta
        }
    }
}

Write-Host "`n== GPU" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader

Write-Host "`n== Ollama" -ForegroundColor Cyan
try {
    $ps = (Invoke-WebRequest -UseBasicParsing http://localhost:11434/api/ps -TimeoutSec 3).Content | ConvertFrom-Json
    foreach ($m in $ps.models) { "  loaded: {0}  ctx={1}" -f $m.name, $m.context_length }
} catch { Write-Host "  server NOT reachable on :11434" -ForegroundColor Red }
$logs = @("$env:TEMP\ollama_serve_err.txt", "$env:LOCALAPPDATA\Ollama\server.log") | Where-Object { Test-Path $_ }
foreach ($l in $logs) {
    $since = (Get-Date).AddHours(-12)
    $t = (Select-String -Path $l -Pattern "truncating input prompt" | Where-Object {
        if ($_.Line -match 'time=(\S+)') { [datetime]$Matches[1] -gt $since } else { $false } }).Count
    $color = if ($t -gt 0) { "Red" } else { "Green" }
    Write-Host ("  prompt truncations in last 12 h ({0}): {1}" -f (Split-Path $l -Leaf), $t) -ForegroundColor $color
}

if (Test-Path logs/chain.log) {
    Write-Host "`n== Chained live runs (logs/chain.log)" -ForegroundColor Cyan
    $c = Get-Content logs/chain.log
    if ($c) { $c | ForEach-Object { "  $_" } } else { "  waiting for the current run to finish" }
}

Write-Host "`n== Recent errors in logs/" -ForegroundColor Cyan
Get-ChildItem logs -Filter *.log -ErrorAction SilentlyContinue | ForEach-Object {
    $e = Select-String -Path $_.FullName -Pattern "Traceback|Error:" | Select-Object -Last 1
    if ($e) { "  $($_.Name): $($e.Line.Trim())" }
}
