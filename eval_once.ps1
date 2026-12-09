param(
    [string]$Model = "bcv9.pt",
    [double]$Gate = 0.6,
    [int]$Count = 3,
    [int]$Minutes = 13,
    [string]$Decks = "AI_Emilia Book",
    [string]$Tag = "",
    [string]$Ensemble = "",
    [switch]$MacroAttack,
    [switch]$HybridRules
)
$ErrorActionPreference = "Stop"
Set-Location "D:\Weiss Schwarz CH-0.6"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

# archive previous result/eval logs so this run is clean
$stamp = if ($Tag) { $Tag } else { Get-Date -Format "HHmmss" }
foreach ($i in 1..$Count) {
    Move-Item "trainer\data\results_inst$i.jsonl" "trainer\data\results_prev_${stamp}_$i.jsonl" -Force -ErrorAction SilentlyContinue
    Move-Item "trainer\data\eval_inst$i.jsonl" "trainer\data\eval_prev_${stamp}_$i.jsonl" -Force -ErrorAction SilentlyContinue
    Move-Item "trainer\data\reward_inst$i.jsonl" "trainer\data\reward_prev_${stamp}_$i.jsonl" -Force -ErrorAction SilentlyContinue
    Remove-Item "trainer\data\results_inst$i.jsonl" -Force -ErrorAction SilentlyContinue
    Remove-Item "trainer\data\eval_inst$i.jsonl" -Force -ErrorAction SilentlyContinue
    Remove-Item "trainer\data\reward_inst$i.jsonl" -Force -ErrorAction SilentlyContinue
}

$deckArr = @()
for ($i = 0; $i -lt $Count; $i++) { $deckArr += $Decks }
& .\trainer\run_parallel.ps1 -Count $Count -Mode model -Model $Model -Gate $Gate -Ensemble $Ensemble -MacroAttack:$MacroAttack -HybridRules:$HybridRules -PlayerDecks $deckArr -AiDecks $deckArr 2>&1 | Select-Object -Last 3

Start-Sleep -Seconds ($Minutes * 60)
& .\trainer\stop_parallel.ps1 | Out-Null

@'
import json, glob, math
def wilson(w, n):
    p = w / n; d = 1 + 1.96**2 / n
    c = (p + 1.96**2 / (2*n)) / d
    h = 1.96 * math.sqrt(p*(1-p)/n + 1.96**2/(4*n*n)) / d
    return p, max(0, c-h), min(1, c+h)
rows = []
for f in sorted(glob.glob("trainer/data/results_inst*.jsonl")):
    rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
w = sum(1 for r in rows if r.get("result") == "p1")
p, lo, hi = wilson(w, len(rows)) if rows else (0, 0, 0)
print(f"RESULT games={len(rows)} wins={w} rate={p*100:.1f}% ci={lo*100:.1f}-{hi*100:.1f}")
'@ | Out-File -FilePath ".tools\_eval_summary.py" -Encoding utf8
python -X utf8 .tools\_eval_summary.py

