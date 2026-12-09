param(
    [string]$Init = "bcv10.pt",
    [int]$Minutes = 40,
    [double]$Lr = 3e-4,
    [double]$Temp = 1.0,
    [double]$Entropy = 0.01,
    [int]$GamesPerUpdate = 2,
    [string]$Tag = "rl3"
)
$ErrorActionPreference = "Stop"
Set-Location "D:\Weiss Schwarz CH-0.6"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
foreach ($i in 1..3) {
    Move-Item "trainer\data\rl_inst$i.jsonl" "trainer\data\rl_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
    Move-Item "trainer\data\results_inst$i.jsonl" "trainer\data\results_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
    Move-Item "trainer\data\reward_inst$i.jsonl" "trainer\data\reward_prev_${Tag}_$i.jsonl" -ErrorAction SilentlyContinue
}
& .\trainer\run_parallel.ps1 -Count 3 -Mode rl -RlInit "../models/$Init" -RlGamesPerUpdate $GamesPerUpdate `
    -RlLr $Lr -RlTemp $Temp -RlEntropy $Entropy -PlayerDecks @('AI_Emilia Book','AI_Emilia Book','AI_Emilia Book') `
    -AiDecks @('AI_Emilia Book','AI_Emilia Book','AI_Emilia Book') 2>&1 | Select-Object -Last 2
Start-Sleep -Seconds ($Minutes * 60)
& .\trainer\stop_parallel.ps1 | Out-Null
@'
import json, glob
g = w = 0
for f in sorted(glob.glob("trainer/data/rl_inst*.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    n = len(rows); ww = sum(1 for r in rows if r.get("win"))
    g += n; w += ww
    print(f, "games", n, "wins", ww)
print(f"TRAIN_GAMES {g} WINS {w} RATE {100*w/max(g,1):.1f}%")
'@ | Out-File -FilePath ".tools\_rl_summary.py" -Encoding utf8
python -X utf8 .tools\_rl_summary.py
