[CmdletBinding()]
param(
    [string]$GameRoot = 'D:\CyberWS CH-0.7',
    [string]$Python = 'python',
    [string]$RunRoot,
    [string]$InitialCheckpoint,
    [ValidateRange(1, 16)][int]$Workers = 4,
    [int[]]$Seeds = @(1208, 4237),
    [int[]]$Milestones = @(4096, 16384, 65536)
)

$ErrorActionPreference = 'Stop'
$game = (Resolve-Path -LiteralPath $GameRoot).Path
$pythonExe = (Get-Command $Python -CommandType Application | Select-Object -First 1).Source
if (!$InitialCheckpoint) { $InitialCheckpoint = Join-Path $PSScriptRoot 'trainer/models/ch07_four_decks_smoke.pt' }
$initial = (Resolve-Path -LiteralPath $InitialCheckpoint).Path
$managed = Join-Path $game 'Weiss Schwarz_Data/Managed/Assembly-CSharp.dll'
if (!$RunRoot) {
    $RunRoot = Join-Path $PSScriptRoot ('reports/ch07-campaign-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$run = [IO.Path]::GetFullPath($RunRoot)
if (Test-Path -LiteralPath $run) { throw "The campaign directory already exists: $run" }
if (!$Seeds.Length -or !$Milestones.Length -or @($Seeds | Sort-Object -Unique).Count -ne $Seeds.Count -or
    @($Seeds | Where-Object { $_ -lt 0 -or $_ -eq 2312 }).Count) { throw 'Supply distinct nonnegative training seeds other than 2312.' }
for ($i = 0; $i -lt $Milestones.Count; $i++) {
    if ($Milestones[$i] -lt 512 -or $Milestones[$i] % 32 -ne 0 -or
        ($i -gt 0 -and $Milestones[$i] -le $Milestones[$i - 1])) {
        throw 'Milestones must increase and be multiples of 32 starting at 512 or above.'
    }
}

$snapshot = Join-Path $run 'source'
foreach ($folder in 'trainer/sim', 'trainer/python', 'decks/ch07', 'models') {
    New-Item -ItemType Directory -Path (Join-Path $snapshot $folder) -Force | Out-Null
}
foreach ($folder in 'trainer/sim', 'trainer/python', 'decks/ch07') {
    $extension = if ($folder -eq 'decks/ch07') { '*.txt' } else { '*.py' }
    Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot $folder) -Filter $extension -File |
        Copy-Item -Destination (Join-Path $snapshot $folder)
}
$initialCopy = Join-Path $snapshot 'models/initial.pt'
Copy-Item -LiteralPath $initial -Destination $initialCopy
$decks = @('--deck', 'bd2', '--deck', 'xingta', '--deck', 'tuizi', '--deck', 'airen')
$arena = Join-Path $snapshot 'trainer/sim/arena.py'
$status = Join-Path $run 'progress.jsonl'
$modelDir = (New-Item -ItemType Directory -Path (Join-Path $run 'models')).FullName
$common = @('--game-root', $game, '--workers', $Workers)
$setup = [ordered]@{
    game_root = $game
    native_assembly_sha256 = (Get-FileHash -LiteralPath $managed).Hash
    initial_checkpoint_sha256 = (Get-FileHash -LiteralPath $initialCopy).Hash
    deck_sha256 = @(Get-ChildItem -LiteralPath (Join-Path $snapshot 'decks/ch07') -File | ForEach-Object {
        @{ deck = $_.BaseName; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash }
    })
    seeds = $Seeds
    milestones = $Milestones
    workers = $Workers
}
$setup | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $run 'manifest.json') -Encoding utf8

function Write-ProgressRow([hashtable]$Row) {
    $Row['time'] = (Get-Date -Format o)
    $line = $Row | ConvertTo-Json -Compress -Depth 5
    Add-Content -LiteralPath $status -Encoding utf8 -Value $line
    Write-Output $line
}

function Invoke-PythonLog([string]$Path, [object[]]$Arguments) {
    $quoted = foreach ($value in (@('-B', '-X', 'utf8') + $Arguments)) {
        $escaped = [regex]::Replace([string]$value, '(\\*)"', '$1$1\"')
        $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
        '"' + $escaped + '"'
    }
    $process = Start-Process -FilePath $pythonExe -ArgumentList ($quoted -join ' ') -WindowStyle Hidden `
        -RedirectStandardOutput $Path -RedirectStandardError "$Path.stderr" -Wait -PassThru
    $exitCode = $process.ExitCode
    $process.Dispose()
    if ($exitCode -ne 0) { throw "Python failed with exit code $exitCode. See $Path.stderr" }
}

function Read-Evaluation([string]$Path) {
    $result = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($result.games -le 0 -or $result.timeouts -ne 0 -or $result.matchups.Count -ne 16 -or
        ($result.first_seat_wins + $result.second_seat_wins) -ne $result.games) {
        throw "Evaluation failed its completion and accounting checks. See $Path"
    }
    if ($result.PSObject.Properties.Name -notcontains 'rule_gaps' -or
        $result.PSObject.Properties.Name -notcontains 'unexpanded_card_macros' -or
        @($result.rule_gaps.PSObject.Properties).Count -gt 0 -or
        @($result.unexpanded_card_macros.PSObject.Properties).Count -gt 0) {
        throw "Evaluation has missing or nonempty rule audits. See $Path"
    }
    return $result
}

try {
    Write-ProgressRow @{ phase = 'validation_started'; directory = $run }
    foreach ($test in 'test_engine.py', 'test_level_selection.py', 'test_arena.py', 'test_recovery.py', 'test_startup.py', 'test_deep_risks.py') {
        $arguments = @(Join-Path $snapshot "trainer/sim/$test")
        if ($test -in @('test_engine.py', 'test_recovery.py', 'test_deep_risks.py')) { $arguments += @('--game-root', $game) }
        Invoke-PythonLog (Join-Path $run "$test.log") $arguments
    }
    $baselinePath = Join-Path $run 'initial-vs-heuristic.json'
    Invoke-PythonLog $baselinePath (@($arena) + $common + @('--evaluate', $initialCopy, '--eval-pairs', 16,
        '--seed', 2312, '--audit-rules') + $decks)
    $baseline = Read-Evaluation $baselinePath
    Write-ProgressRow @{ phase = 'baseline_completed'; games = $baseline.games;
        learner_wins = $baseline.p1_wins + $baseline.p2_wins; engine_signature = $baseline.engine_signature }

    foreach ($seed in $Seeds) {
        $previous = $initialCopy
        $mode = '--init'
        foreach ($target in $Milestones) {
            $stem = "seed-$seed-games-$target"
            $model = Join-Path $modelDir "$stem.pt"
            $trainPath = Join-Path $run "$stem-train.jsonl"
            Write-ProgressRow @{ phase = 'training_started'; seed = $seed; target_games = $target }
            Invoke-PythonLog $trainPath (@($arena) + $common + @($mode, $previous, '--out', $model,
                '--seed', $seed, '--games', $target, '--warmup-games', 0, '--batch-games', 32,
                '--eval-every', 2048, '--eval-pairs', 2) + $decks)
            $training = @(Get-Content -LiteralPath $trainPath -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json })
            $batches = @($training | Where-Object phase -EQ 'selfplay')
            if (!$batches.Count -or $batches[-1].games -ne $target -or
                ($batches.timeouts | Measure-Object -Sum).Sum -or !(Test-Path -LiteralPath $model)) {
                throw "Training failed its completion and timeout checks. See $trainPath"
            }

            $evalPath = Join-Path $run "$stem-vs-heuristic.json"
            Invoke-PythonLog $evalPath (@($arena) + $common + @('--evaluate', $model, '--seed', 2312, '--eval-pairs', 16))
            $result = Read-Evaluation $evalPath
            $headToHeadPath = Join-Path $run "$stem-vs-initial.json"
            Invoke-PythonLog $headToHeadPath (@($arena) + $common + @('--evaluate', $model, '--opponent', $initialCopy,
                '--seed', 2312, '--eval-pairs', 16) + $decks)
            $headToHead = Read-Evaluation $headToHeadPath
            Write-ProgressRow @{ phase = 'milestone_completed'; seed = $seed; total_training_games = $target;
                eval_games = $result.games; heuristic_wins = $result.p1_wins + $result.p2_wins;
                head_to_head_wins = $headToHead.p1_wins + $headToHead.p2_wins; model = $model }
            $previous = $model
            $mode = '--resume'
        }
    }
    Write-ProgressRow @{ phase = 'completed'; directory = $run }
} catch {
    Write-ProgressRow @{ phase = 'failed'; reason = $_.Exception.Message; directory = $run }
    throw
}
