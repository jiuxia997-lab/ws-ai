# Start N parallel Weiss Schwarz instances, each with its own bridge server.
# Assumes folders train_client, train_client2, ... train_clientN exist.
#
#   .\run_parallel.ps1 -Count 3 -Mode collect
#   .\run_parallel.ps1 -Count 2 -Mode model -ModelP1 -Model ..\models\bc1.pt
#
param(
    [int]$Count = 3,
    [ValidateSet('collect', 'echo', 'model', 'heuristic', 'rl')]
    [string]$Mode = 'collect',
    [string]$Model = '../models/bc1.pt',
    [string]$Ensemble = '',
    [switch]$ModelP1,
    [double]$Gate = 0,
    [string]$RlInit = '../models/bcv5.pt',
    [int]$RlGamesPerUpdate = 3,
    [double]$RlLr = 3e-4,
    [double]$RlTemp = 1.0,
    [double]$RlEntropy = 0.02,
    [switch]$RlTrajectory,
    [switch]$MacroAttack,
    [switch]$MacroHeuristic,
    [switch]$HybridRules,
    [string]$CardData = '',
    [int]$RuleLowDeck = 10,
    [int]$RuleAccel = 1,
    [int]$RuleHold = 1,
    [int]$RulePlayer = 1,
    [string[]]$PlayerDecks = @('AI_Emilia Book', 'AI_Emilia Book', 'AI_ShionAqua', 'AI_Emilia Book', 'AI_Mushoku'),
    [string[]]$AiDecks = @('AI_Mushoku', 'AI_Emilia Book', 'AI_Emilia Book', 'AI_ShionAqua', 'AI_Emilia Book'),
    [int[]]$RealClimaxOn = @()
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

& "$PSScriptRoot\stop_parallel.ps1"

for ($i = 0; $i -lt $Count; $i++) {
    $inst = if ($i -eq 0) { 'train_client' } else { "train_client$($i + 1)" }
    $dir = Join-Path $root $inst
    if (-not (Test-Path "$dir\Weiss Schwarz.exe")) { Write-Warning "missing $inst, skipped"; continue }

    $bridgePort = 5555 + $i
    $netPort = 7777 + $i
    $p1 = $PlayerDecks[$i % $PlayerDecks.Count]
    $p2 = $AiDecks[$i % $AiDecks.Count]
    $teacherP1 = 'true'
    if ($Mode -eq 'model' -and $ModelP1) { $teacherP1 = 'false' }
    $realClimax = if ($RealClimaxOn -contains ($i + 1)) { 'true' } else { 'false' }
    $macroCfg = if ($MacroAttack -and ($Mode -eq 'model' -or $Mode -eq 'echo')) { 'true' } else { 'false' }
    $macroHeurCfg = if ($MacroHeuristic) { 'true' } else { 'false' }

    $cfg = @"
[General]
TimeScale = 50
AutoStart = true
PlayerDeck = $p1
AiDeck = $p2
LogDecisions = false
FastRender = true
DisableRender = false
UseTeacher = true
UseTeacherP1 = $teacherP1
UseTeacherP2 = true
RealClimaxRatio = $realClimax
MacroAttackP1 = $macroCfg
MacroAttackHeuristic = $macroHeurCfg
ModelTypes = mulligan,level,clock,add_hand,discard,rest,sacrifice,target
BridgePort = $bridgePort
NetworkPort = $netPort
"@
    Set-Content "$dir\BepInEx\config\com.ws.train.cfg" $cfg -Encoding ascii

    $out = "../data/decisions_inst$($i + 1).jsonl"
    $res = "../data/results_inst$($i + 1).jsonl"
    $srvArgs = @('bridge_server.py', '--mode', $Mode, '--port', "$bridgePort", '--out', $out, '--results', $res, '--reward-log', "../data/reward_inst$($i + 1).jsonl", '--reward-config', '../config/reward.json')
    if ($Mode -eq 'model') {
        $modelPath = $Model
        if (-not (Test-Path $modelPath)) { $modelPath = "../models/$Model" }
        $srvArgs += @('--model', $modelPath, '--model-player', '1', '--gate', "$Gate", '--log-model', "../data/eval_inst$($i + 1).jsonl")
        if ($HybridRules) {
            $srvArgs += @('--hybrid-rules','1','--card-data','..\data\cards_rezero')
        }
        if ($Ensemble) {
            $ensPaths = @()
            foreach ($e in $Ensemble.Split(',')) {
                $e = $e.Trim()
                if (-not $e) { continue }
                if (Test-Path $e) { $ensPaths += $e } else { $ensPaths += "../models/$e" }
            }
            $srvArgs += @('--ensemble', ($ensPaths -join ','))
        }
    }
    if ($Mode -eq 'heuristic') {
        $srvArgs += @('--rule-player', "$RulePlayer", '--rule-low-deck', "$RuleLowDeck", '--rule-accel', "$RuleAccel", '--rule-hold', "$RuleHold", '--log-model', "../data/heur_inst$($i + 1).jsonl")
        if ($CardData) { $srvArgs += @('--card-data', $CardData) }
    }
    if ($Mode -eq 'rl') {
        $srvArgs += @('--rl-init', $RlInit, '--rl-save', "../models/rl_inst$($i + 1).pt",
            '--rl-games-per-update', "$RlGamesPerUpdate", '--rl-lr', "$RlLr",
            '--rl-temp', "$RlTemp", '--rl-entropy', "$RlEntropy",
            '--rl-log', "../data/rl_inst$($i + 1).jsonl")
        if ($RlTrajectory) { $srvArgs += @('--rl-trajectory', "../data/rl_traj_inst$($i + 1).jsonl") }
    }
    Start-Process -FilePath 'python' -ArgumentList $srvArgs -WorkingDirectory "$root\trainer\python" `
        -RedirectStandardOutput "$root\trainer\data\bridge_inst$($i + 1).log" `
        -RedirectStandardError "$root\trainer\data\bridge_inst$($i + 1).err" | Out-Null

    Remove-Item "$dir\ws_train.log" -ErrorAction SilentlyContinue
    Start-Process -FilePath "$dir\Weiss Schwarz.exe" `
        -ArgumentList 'noUpdate', '-screen-width', '640', '-screen-height', '360', '-popupwindow', '-screen-fullscreen', '0' `
        -WorkingDirectory $dir
    Write-Host "instance $($i + 1): bridge=$bridgePort net=$netPort decks=$p1 vs $p2"
    Start-Sleep -Seconds 2
}
Write-Host "started $Count instances (mode=$Mode)"


