[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Client,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Plugin,
    [Parameter(Mandatory)][string]$Python,
    [string]$Checkpoint,
    [ValidateRange(0,3)][int]$Seat = 0,
    [ValidateRange(1,50)][int]$Games = 2,
    [ValidateRange(1024,65535)][int]$Port = 17900,
    [ValidateRange(1024,65535)][int]$NetworkPort = 17901,
    [string]$Deck1 = 'bd2',
    [string]$Deck2 = 'tuizi',
    [ValidateRange(10,7200)][int]$TimeoutSeconds = 240
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$game = (Resolve-Path -LiteralPath $Client).Path
$exe = Join-Path $game 'Weiss Schwarz.exe'
$assembly = Join-Path $game 'Weiss Schwarz_Data\Managed\Assembly-CSharp.dll'
$expected = 'AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7'
if ((Get-FileHash -LiteralPath $assembly).Hash -ne $expected) { throw 'Expected the frozen CH-0.7 assembly.' }
if (!$game.StartsWith('D:\temp\ws-phase2-', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use an isolated experimental client under D:\temp\ws-phase2-* on this machine.'
}
if ($Seat -ne 0 -and !$Checkpoint) { throw 'A model seat requires a checkpoint.' }
$out = (New-Item -ItemType Directory -Path $Output).FullName
$runtime = Join-Path $game 'BepInEx'
$trace = Join-Path $game 'native_policy.jsonl'
$runLog = Join-Path $game 'ws_train.log'
$config = Join-Path $runtime 'config\com.ws.train.cfg'
$lock = [IO.File]::Open((Join-Path $game 'native-probe.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$server = $null
$process = $null
function QuotePath([string]$value) { '"' + ([IO.Path]::GetFullPath($value)) + '"' }
try {
    foreach ($old in @($trace, $runLog, (Join-Path $runtime 'LogOutput.log'))) {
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
RecordReplay = false
LogDecisions = false
FastRender = false
DisableRender = false
UseTeacher = true
UseTeacherP1 = true
UseTeacherP2 = true
ArenaSeat = $Seat
NativeProtocol = true
BridgePort = $Port
NetworkPort = $NetworkPort
"@ | Set-Content -LiteralPath $config -Encoding ascii
    Copy-Item -LiteralPath $config -Destination $out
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
            Start-Sleep -Seconds 2
            break
        }
        if ($clock.Elapsed.TotalSeconds -ge $TimeoutSeconds) { $status = 'timeout'; break }
        Start-Sleep -Milliseconds 500
    }
    [ordered]@{seat=$Seat;p1_deck=$Deck1;p2_deck=$Deck2;games_requested=$Games;terminal_count=$terminals;status=$status;seconds=$clock.Elapsed.TotalSeconds
        peak_working_bytes=$peakWorking;peak_private_bytes=$peakPrivate;cpu_seconds=$cpu;port=$Port;network_port=$NetworkPort} |
        ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $out 'summary.json')
    Write-Output "$status $terminals/$Games games $($clock.Elapsed.TotalSeconds)s ($out)"
} finally {
    if ($process -and !$process.HasExited) { Stop-Process -Id $process.Id; $process.WaitForExit() }
    if ($server -and !$server.HasExited) { Stop-Process -Id $server.Id; $server.WaitForExit() }
    foreach ($name in @('ws_train.log','native_policy.jsonl','BepInEx\LogOutput.log')) {
        $file = Join-Path $game $name
        if (Test-Path -LiteralPath $file) { Copy-Item -LiteralPath $file -Destination $out }
    }
    $lock.Dispose()
}
