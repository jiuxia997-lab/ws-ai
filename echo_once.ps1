param([int]$Count = 3, [int]$Minutes = 15, [string]$Tag = "echo")
$ErrorActionPreference = "Stop"
Set-Location "D:\Weiss Schwarz CH-0.6"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
foreach ($i in 1..$Count) {
    Move-Item "trainer\data\results_inst$i.jsonl" "trainer\data\results_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
    Move-Item "trainer\data\eval_inst$i.jsonl" "trainer\data\eval_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
    Move-Item "trainer\data\reward_inst$i.jsonl" "trainer\data\reward_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
}
$decks = @()
for ($i = 0; $i -lt $Count; $i++) { $decks += "AI_Emilia Book" }
& .\trainer\run_parallel.ps1 -Count $Count -Mode echo -PlayerDecks $decks -AiDecks $decks 2>&1 | Select-Object -Last 2
Start-Sleep -Seconds ($Minutes * 60)
& .\trainer\stop_parallel.ps1 | Out-Null
python -X utf8 .tools\_eval_summary.py
