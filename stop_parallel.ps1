# Stop all parallel game instances and bridge servers started by run_parallel.ps1.
Get-Process 'Weiss Schwarz' -ErrorAction SilentlyContinue | Stop-Process -Force

# Get-Process objects do not expose CommandLine; use CIM to find bridge_server.py processes
# (otherwise stale decision servers keep listening on 5555+i after the games exit).
$bridges = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*bridge_server.py*' }
foreach ($b in $bridges) {
    try { Stop-Process -Id $b.ProcessId -Force -ErrorAction Stop } catch { }
}
Write-Host ('stopped all Weiss Schwarz instances and {0} bridge server(s)' -f @($bridges).Count)
