[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$IsolationRoot,
    [Parameter(Mandatory)][string]$SourceClient,
    [Parameter(Mandatory)][string]$Client,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Plugin,
    [Parameter(Mandatory)][ValidatePattern('^[A-Fa-f0-9]{64}$')][string]$PluginSha256,
    [Parameter(Mandatory)][string]$Python,
    [string]$Checkpoint,
    [ValidatePattern('^[A-Fa-f0-9]{64}$')][string]$CheckpointSha256,
    [ValidateRange(0,3)][int]$Seat = 0,
    [ValidateRange(1,50)][int]$Games = 2,
    [ValidateRange(1024,65535)][int]$Port = 17900,
    [ValidateRange(1024,65535)][int]$NetworkPort = 17901,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Deck1 = 'bd2',
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Deck2 = 'tuizi',
    [ValidateRange(10,7200)][int]$TimeoutSeconds = 240,
    [switch]$CounterDepartureFixture,
    [int]$SampleSeed = -1,
    [switch]$MixedProbe,
    [switch]$ActiveEpisode,
    [switch]$RejectFirstMain,
    [switch]$RecordReplay,
    [switch]$ReplayHandProbe,
    [switch]$ReplayPhaseProbe,
    [switch]$ActProbe,
    [switch]$ActEnumerate,
    [switch]$ActExecuteExperiment,
    [ValidateRange(0,2)][int]$FixtureBrdAct = 0,
    [ValidateSet('native','accept','decline')][string]$FixtureBrdAnswer = 'native',
    [switch]$FixtureActFault,
    [ValidateSet('STS/W140-008','STS/W140-013','STS/W140-019','STS/W140-024','STS/W140-077')][string]$FixtureRecoveryCard,
    [switch]$FixtureRecoveryEmpty,
    [switch]$FixtureRecall,
    [switch]$FixtureActRevoke
)
$ErrorActionPreference = 'Stop'
if ($CounterDepartureFixture -and (!$ActiveEpisode -or $Games -ne 1 -or $RejectFirstMain -or
    ($Seat -eq 1 -and $Deck1 -ne 'bd2') -or ($Seat -eq 2 -and $Deck2 -ne 'bd2'))) {
    throw 'Counter departure requires one isolated bd2 controlled seat'
}
if ($SampleSeed -ne -1 -and (!$MixedProbe -or $SampleSeed -lt 0)) { throw "Sampling requires MixedProbe and nonnegative seed" }
if ($MixedProbe -and (!$ActiveEpisode -or $Games -ne 1 -or $RejectFirstMain -or $CounterDepartureFixture)) { throw 'MixedProbe requires one isolated ordinary episode' }
if ($RejectFirstMain -and !$ActiveEpisode) { throw 'Rejection requires ActiveEpisode' }
if ($ActiveEpisode -and ($Seat -notin @(1,2) -or $ActExecuteExperiment -or $RecordReplay)) {
    throw 'ActiveEpisode requires isolated, single-seat games without ACT experiments or replay'
}
if ($ReplayPhaseProbe -and (!$RecordReplay -or $Games -ne 1)) { throw 'Directed phase capture requires one isolated V6 replay' }
if ($ReplayHandProbe -and !$RecordReplay) { throw 'ReplayHandProbe requires isolated V6 replay' }
if ($RecordReplay -and ($Seat -ne 0 -or !$ActEnumerate)) {
    throw 'Replay comparison requires V6 on both seats and ActEnumerate.'
}
if ($ActExecuteExperiment -and (!$ActEnumerate -or $Seat -eq 0)) {
    throw 'ActExecuteExperiment requires ActEnumerate and a model seat.'
}
if ($FixtureBrdAct -and (!$ActExecuteExperiment -or $Deck1 -ne 'bd2' -or $Seat -ne 1)) {
    throw 'FixtureBrdAct requires an experimental bd2 model on seat 1.'
}
if ($FixtureBrdAnswer -ne 'native' -and $FixtureBrdAct -ne 1) {
    throw 'A scripted cost choice requires the experimental BRD ordinal 1 fixture.'
}
if ($FixtureActFault -and ($FixtureBrdAct -ne 1 -or $FixtureBrdAnswer -ne 'accept')) {
    throw 'FixtureActFault requires the directed BRD ordinal 1 accepting fixture.'
}
if ($FixtureRecoveryCard -and (!$ActExecuteExperiment -or $Deck1 -notin @('xingta','xingta_actprobe','act_grant_probe') -or $Seat -ne 1 -or $FixtureBrdAct)) {
    throw 'FixtureRecoveryCard requires an experimental xingta model on seat 1.'
}
if ($FixtureRecoveryEmpty -and $FixtureRecoveryCard -ne 'STS/W140-024') {
    throw 'FixtureRecoveryEmpty requires the directed single-recovery contract.'
}
if ($FixtureRecall -and (!$ActExecuteExperiment -or $Deck1 -ne 'act_grant_probe' -or $Seat -ne 1 -or $FixtureBrdAct -or $FixtureRecoveryCard)) {
    throw 'FixtureRecall requires the experimental act_grant_probe deck on seat 1.'
}
if ($FixtureActRevoke -and (!$ActExecuteExperiment -or !$ActProbe -or $Deck1 -ne 'act_revoke_probe' -or $Deck2 -ne 'bd2' -or $Seat -ne 3 -or $FixtureBrdAct -or $FixtureRecoveryCard -or $FixtureRecall)) {
    throw 'FixtureActRevoke requires act_revoke_probe versus bd2 with both model seats and the ACT probe.'
}
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'NativeProbePaths.ps1')
$paths = Get-NativeProbePaths $IsolationRoot $SourceClient $Client $Output
$game = $paths.Client
$out = $paths.Output
$linked = Get-ChildItem -LiteralPath $game -Force -Recurse -Attributes ReparsePoint | Select-Object -First 1
if ($linked) { throw "Client contains a reparse point: $($linked.FullName)" }

$exe = Join-Path $game 'Weiss Schwarz.exe'
$assembly = Join-Path $game 'Weiss Schwarz_Data\Managed\Assembly-CSharp.dll'
$expected = 'AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7'
if ((Get-FileHash -LiteralPath $assembly).Hash -ne $expected) { throw 'Expected the frozen CH-0.7 assembly.' }
if ((Get-FileHash -LiteralPath $Plugin).Hash -ne $PluginSha256) { throw 'Plugin SHA256 does not match.' }
if ($Seat -ne 0 -and (!$Checkpoint -or !$CheckpointSha256)) {
    throw 'A model seat requires a checkpoint and its trusted SHA256.'
}
if ($Checkpoint -and (!$CheckpointSha256 -or (Get-FileHash -LiteralPath $Checkpoint).Hash -ne $CheckpointSha256)) {
    throw 'Checkpoint SHA256 does not match.'
}
foreach ($deck in @($Deck1, $Deck2)) {
    if (!(Test-Path -LiteralPath (Join-Path $repo "decks\ch07\$deck.txt") -PathType Leaf)) {
        throw "Unknown CH-0.7 deck: $deck"
    }
}
if ($Port -eq $NetworkPort) { throw 'Bridge and network ports must be different.' }
foreach ($entry in @('Weiss Schwarz.exe','winhttp.dll','doorstop_config.ini',
    'BepInEx\core\BepInEx.dll','BepInEx\core\0Harmony.dll','BepInEx\core\BepInEx.Preloader.dll')) {
    if (!(Test-Path -LiteralPath (Join-Path $game $entry) -PathType Leaf)) { throw "Missing runtime file: $entry" }
}
foreach ($entry in @('BepInEx\plugins','BepInEx\config')) {
    if (!(Test-Path -LiteralPath (Join-Path $game $entry) -PathType Container)) { throw "Missing runtime directory: $entry" }
}
$extraPlugins = @(Get-ChildItem -LiteralPath (Join-Path $game 'BepInEx\plugins') -File -Recurse -Filter '*.dll' |
    Where-Object { $_.FullName -ne (Join-Path $game 'BepInEx\plugins\WsTrainPlugin.dll') })
if ($extraPlugins.Count -gt 0) { throw 'Remove other plugin DLLs from the probe copy before launching.' }

$runtime = Join-Path $game 'BepInEx'
$trace = Join-Path $game 'native_policy.jsonl'
$runLog = Join-Path $game 'ws_train.log'
$config = Join-Path $runtime 'config\com.ws.train.cfg'
$lock = [IO.File]::Open((Join-Path $game 'native-probe.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$server = $null
$process = $null
function QuotePath([string]$value) { '"' + ([IO.Path]::GetFullPath($value)) + '"' }
try {
    $paths = Get-NativeProbePaths $IsolationRoot $SourceClient $Client $Output
    New-Item -ItemType Directory -Path $paths.Output -ErrorAction Stop | Out-Null
    $outputCreated = $true
    $logs = @($trace, $runLog, (Join-Path $runtime 'LogOutput.log'))
    if ($RecordReplay) { $logs += Join-Path $game 'native_replay.jsonl' }
    foreach ($old in $logs) {
        if (Test-Path -LiteralPath $old) {
            Move-Item -LiteralPath $old -Destination (Join-Path $out ('previous-' + (Split-Path -Leaf $old)))
        }
    }
    Copy-Item -LiteralPath $Plugin -Destination (Join-Path $runtime 'plugins\WsTrainPlugin.dll') -Force
    $deckPath = Join-Path $runtime 'offline-decks'
    New-Item -Force -ItemType Directory -Path $deckPath | Out-Null
    Copy-Item -LiteralPath (Join-Path $repo "decks\ch07\$Deck1.txt") -Destination (Join-Path $deckPath 'WsTrainP1.txt') -Force
    Copy-Item -LiteralPath (Join-Path $repo "decks\ch07\$Deck2.txt") -Destination (Join-Path $deckPath 'WsTrainP2.txt') -Force
    @"
[General]
TimeScale = 24
AutoStart = true
StopAfterGames = $Games
PlayerDeck = WsTrainP1
AiDeck = WsTrainP2
OfflineDeckV6 = true
TraceEffects = false
RecordReplay = $($RecordReplay.IsPresent.ToString().ToLower())
ReplayPhaseProbe = $($ReplayPhaseProbe.IsPresent.ToString().ToLower())
ReplayHandProbe = $($ReplayHandProbe.IsPresent.ToString().ToLower())
LogDecisions = false
ActProbe = $($ActProbe.IsPresent.ToString().ToLower())
ActEnumerate = $($ActEnumerate.IsPresent.ToString().ToLower())
ActExecuteExperiment = $($ActExecuteExperiment.IsPresent.ToString().ToLower())
FixtureBrdAct = $FixtureBrdAct
FixtureBrdAnswer = $FixtureBrdAnswer
FixtureRecoveryCard = $FixtureRecoveryCard
FixtureRecoveryEmpty = $($FixtureRecoveryEmpty.IsPresent.ToString().ToLower())
FixtureRecall = $($FixtureRecall.IsPresent.ToString().ToLower())
FixtureActRevoke = $($FixtureActRevoke.IsPresent.ToString().ToLower())
FixtureActFault = $($FixtureActFault.IsPresent.ToString().ToLower())
FastRender = false
DisableRender = false
UseTeacher = true
UseTeacherP1 = true
UseTeacherP2 = true
ArenaSeat = $Seat
NativeProtocol = true
CounterDepartureFixture = $($CounterDepartureFixture.IsPresent.ToString().ToLower())
MixedProbe = $($MixedProbe.IsPresent.ToString().ToLower())
IsolatedEpisode = $($ActiveEpisode.IsPresent.ToString().ToLower())
BridgePort = $Port
NetworkPort = $NetworkPort
"@ | Set-Content -LiteralPath $config -Encoding ascii
    Copy-Item -LiteralPath $config -Destination $out
    if ((Get-FileHash -LiteralPath (Join-Path $runtime 'plugins\WsTrainPlugin.dll')).Hash -ne $PluginSha256) {
        throw 'Installed probe plugin SHA256 does not match.'
    }
    $fingerprints = [ordered]@{assembly=$expected;plugin=(Get-FileHash -LiteralPath $Plugin).Hash
        p1=(Get-FileHash -LiteralPath (Join-Path $deckPath 'WsTrainP1.txt')).Hash
        p2=(Get-FileHash -LiteralPath (Join-Path $deckPath 'WsTrainP2.txt')).Hash
        config=(Get-FileHash -LiteralPath $config).Hash
        weights=if ($Checkpoint) { (Get-FileHash -LiteralPath $Checkpoint).Hash } else { $null }}
    $fingerprints | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $out 'fingerprints.json')
    if ($Seat -ne 0) {
        $adapter = Join-Path $repo 'trainer\sim\native_arena.py'
        $serverOut = Join-Path $out 'server.log'
        $serverArgs = @('-B','-X','utf8',(QuotePath $adapter),'serve','--checkpoint',(QuotePath $Checkpoint),
            '--port',$Port,'--output',(QuotePath (Join-Path $out 'predictions.jsonl')))
        if ($FixtureBrdAct) { $serverArgs += @('--fixture-brd-act', $FixtureBrdAct) }
        if ($FixtureRecoveryCard) { $serverArgs += @('--fixture-recovery-card', $FixtureRecoveryCard) }
        if ($ActiveEpisode) {
            $adapter = Join-Path $repo 'trainer\sim\native_active.py'
            $serverArgs = @('-B','-X','utf8',(QuotePath $adapter),'--checkpoint',(QuotePath $Checkpoint),
                '--port',$Port,'--output',(QuotePath (Join-Path $out 'predictions.jsonl')),
                '--trace',(QuotePath $trace),'--seat',$Seat,'--games',$Games)
            if ($CounterDepartureFixture) { $serverArgs += '--counter-fixture' }
            if ($SampleSeed -ge 0) { $serverArgs += @('--sample-seed', $SampleSeed) }
            if ($RejectFirstMain) { $serverArgs += '--reject-first-main' }
        }
        $server = Start-Process -FilePath $Python -ArgumentList $serverArgs -WorkingDirectory $out -WindowStyle Hidden -PassThru -RedirectStandardOutput $serverOut -RedirectStandardError (Join-Path $out 'server.err')
        $ready = [Diagnostics.Stopwatch]::StartNew()
        while (!(Select-String -Quiet -LiteralPath $serverOut -Pattern '^READY ')) {
            if ($server.HasExited -or $ready.Elapsed.TotalSeconds -ge 40) { throw "Policy did not start. See $out" }
            Start-Sleep -Milliseconds 250
        }
    }
    $unityArgs = @('-batchmode','-nographics','-logFile',(QuotePath (Join-Path $out 'unity-player.log')))
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process -FilePath $exe -ArgumentList $unityArgs -WorkingDirectory $game -WindowStyle Hidden -PassThru
    $terminals = 0
    $cpu = 0
    $peakPrivate = 0
    $peakWorking = 0
    $status = 'process_exit'
    while (!$process.HasExited) {
        $process.Refresh()
        if (!$process.HasExited) { $cpu = $process.TotalProcessorTime.TotalSeconds }
        $peakPrivate = [Math]::Max($peakPrivate, $process.PrivateMemorySize64)
        $peakWorking = [Math]::Max($peakWorking, $process.WorkingSet64)
        if (Test-Path -LiteralPath $runLog) {
            $terminals = @(Select-String -LiteralPath $runLog -Pattern 'GAME_END n=').Count
        }
        if ($terminals -ge $Games) {
            $status = 'requested_terminals'
            [ordered]@{event='terminal_observed'; utc=[DateTimeOffset]::UtcNow.ToString('o')} |
                ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $out 'lifecycle.jsonl')
            Start-Sleep -Seconds 2
            break
        }
        if ($clock.Elapsed.TotalSeconds -ge $TimeoutSeconds) { $status = 'timeout'; break }
        Start-Sleep -Milliseconds 500
    }
    if (Test-Path -LiteralPath $runLog) {
        $terminals = @(Select-String -LiteralPath $runLog -Pattern 'GAME_END n=').Count
    }
    if ($status -eq 'process_exit' -and $terminals -ge $Games) { $status = 'requested_terminals' }
    [ordered]@{seat=$Seat;p1_deck=$Deck1;p2_deck=$Deck2;games_requested=$Games;terminal_count=$terminals;status=$status;seconds=$clock.Elapsed.TotalSeconds
        peak_working_bytes=$peakWorking;peak_private_bytes=$peakPrivate;cpu_seconds=$cpu;port=$Port;network_port=$NetworkPort} |
        ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $out 'summary.json')
    Write-Output "$status $terminals/$Games games $($clock.Elapsed.TotalSeconds)s ($out)"
} finally {
    if ($process -and !$process.HasExited) {
        [ordered]@{event='stop_client'; utc=[DateTimeOffset]::UtcNow.ToString('o')} |
            ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $out 'lifecycle.jsonl')
        Stop-Process -Id $process.Id
        $process.WaitForExit()
        # Keep the bridge alive briefly so it records the peer disconnect.
        if ($server -and !$server.HasExited) { Start-Sleep -Milliseconds 500 }
    }
    if ($server -and !$server.HasExited) { Stop-Process -Id $server.Id; $server.WaitForExit() }
    $files = @('ws_train.log','native_policy.jsonl','BepInEx\LogOutput.log')
    if ($RecordReplay) { $files += 'native_replay.jsonl' }
    foreach ($name in $files) {
        $file = Join-Path $game $name
        if ($outputCreated -and (Test-Path -LiteralPath $file)) { Copy-Item -LiteralPath $file -Destination $out }
    }
    $lock.Dispose()
}
