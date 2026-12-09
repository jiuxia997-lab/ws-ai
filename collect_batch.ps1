param([int]$Count = 3, [int]$Minutes = 150, [string]$Tag = 'batch')
$ErrorActionPreference = 'Continue'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$root = Split-Path -Parent $PSScriptRoot
& "$root\trainer\run_parallel.ps1" -Count $Count -Mode collect
Start-Sleep -Seconds ($Minutes * 60)
& "$root\trainer\stop_parallel.ps1"
Start-Sleep -Seconds 3
$total = 0
foreach ($i in 1..$Count) {
    $p = "$root\trainer\data\decisions_inst$i.jsonl"
    if (Test-Path $p) {
        $n = (Get-Content $p | Measure-Object -Line).Lines
        $total += $n
        Write-Output "inst$i decisions=$n"
    }
}
Write-Output "TOTAL decisions=$total tag=$Tag"
