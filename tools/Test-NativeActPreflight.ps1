[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Plugin,
    [string]$GameRoot = $env:WS_GAME_ROOT
)
$ErrorActionPreference = 'Stop'
if (!$GameRoot) { throw 'Set WS_GAME_ROOT to the CH-0.7 client.' }

# Reflection fixtures for the compiled plugin. These tests never start the client
# or call Unity methods on the uninitialized objects.
$managed = Join-Path $GameRoot 'Weiss Schwarz_Data/Managed'
foreach ($dir in @($managed, (Join-Path $GameRoot 'BepInEx/core'))) {
    foreach ($file in (Get-ChildItem -LiteralPath $dir -Filter '*.dll')) {
        if ($file.BaseName -match '^(Unity|Mirror|Assembly-CSharp$|netstandard|System|BepInEx|0Harmony)') {
            try { [Reflection.Assembly]::LoadFrom($file.FullName) | Out-Null } catch {}
        }
    }
}
$assembly = [Reflection.Assembly]::LoadFrom((Resolve-Path -LiteralPath $Plugin).Path)
$guard = $assembly.GetType('WsTrain.ReplayTrace').GetMethod('GuardCounter', [Reflection.BindingFlags]'NonPublic,Static')
foreach ($seat in 1,2) {
    $argsGuard = @($true, $true, $true, (3 - $seat), $seat, $true, $false)
    if (!$guard.Invoke($null, $argsGuard)) { throw 'Missing opponent null guard' }
    foreach ($idx in 0,1,2,3,5,6) {
        $bad = $argsGuard.Clone()
        if ($idx -eq 3) { $bad[3] = $seat } else { $bad[$idx] = !$bad[$idx] }
        if ($guard.Invoke($null, $bad)) { throw "Unexpected V6 guard $seat/$idx" }
    }
}
Write-Output 'PASS V6 counter guard both seats, disabled and non-null controls'
$native = [Reflection.Assembly]::LoadFrom((Join-Path $managed 'Assembly-CSharp.dll'))
$all = [Reflection.BindingFlags]'Public,NonPublic,Instance,Static'
$aiType = $assembly.GetType('WsTrain.RemoteAI')
$decisionType = $assembly.GetType('WsTrain.NativeDecision')
$offerType = $assembly.GetType('WsTrain.NativeActOffer')
$playerType = $native.GetType('Player')
$ai = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($aiType)
$validate = $aiType.GetMethod('ValidateAct', $all)
$revalidate = $offerType.GetMethod('Revalidate', $all)
$active = $aiType.GetField('activeExperimentalAct', $all)
$episode = $decisionType.GetField('Episode', $all)

function Assert-Equal($actual, $expected, $label) {
    if ($actual -ne $expected) { throw "$label expected $expected; got $actual" }
    Write-Output "PASS $label"
}

function New-Decision([int]$number) {
    $decision = [Activator]::CreateInstance($decisionType, $true)
    $episode.SetValue($decision, $number)
    return $decision
}

$empty = New-Decision 1
Assert-Equal ($validate.Invoke($ai, @($empty))) 'missing_offer' 'missing captured offer'
Assert-Equal ($validate.Invoke($ai, @($empty))) 'duplicate_request' 'same decision cannot be attempted twice'

$other = New-Decision 1
$active.SetValue($ai, (New-Decision 1))
Assert-Equal ($validate.Invoke($ai, @($other))) 'active_execution' 'same-episode reentry'
Assert-Equal ($validate.Invoke($ai, @($other))) 'duplicate_request' 'reentry consumes only that request'
Assert-Equal ($validate.Invoke($ai, @((New-Decision 2)))) 'missing_offer' 'old context cannot block next episode'

$offer = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($offerType)
$owner = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($playerType)
$otherPlayer = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($playerType)
$offerType.GetField('owner', $all).SetValue($offer, $owner)
Assert-Equal ($revalidate.Invoke($offer, [object[]]@($otherPlayer, $null, 1, 1))) 'stale_turn_or_phase' 'wrong player instance'

$canUse = $offerType.GetField('CanUseAct', $all).GetValue($null)
Assert-Equal $canUse.ReturnType.FullName 'System.Boolean' 'native CanUseAct signature'
Assert-Equal $canUse.GetParameters()[0].ParameterType.FullName 'CardEffect' 'native CanUseAct effect argument'

# Exercise the settlement classifier with a native CardEffect-shaped fixture.
$settlementType = $assembly.GetType('WsTrain.NativeActSettlement')
$costType = $settlementType.GetNestedType('CostEvidence', [Reflection.BindingFlags]::NonPublic)
$result = $settlementType.GetMethod('Result', $all)
$actType = $assembly.GetType('WsTrain.NativeAction')
$effectType = $native.GetType('CardEffect')
$effect = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($effectType)
$linesField = $effectType.GetField('lines', $all)
$lines = [Activator]::CreateInstance($linesField.FieldType)
$linesField.SetValue($effect, $lines)
$action = [Activator]::CreateInstance($actType, $true)
$actType.GetField('Kind').SetValue($action, 'use_act')
$actType.GetField('Effect').SetValue($action, $effect)
$decision = New-Decision 1
$decisionType.GetField('Action').SetValue($decision, $action)
$constructor = $settlementType.GetConstructors($all)[0]
$run = $constructor.Invoke([object[]]@($null, $decision, $null))

Assert-Equal ($result.Invoke($run, @())) 'evidence_missing' 'a return without evidence cannot settle'
$root = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($costType)
$costType.GetField('Supported').SetValue($root, $true)
$costType.GetField('StockPaid').SetValue($root, 1)
$costType.GetField('ExpectedStock').SetValue($root, 1)
$costs = $settlementType.GetField('costs', $all).GetValue($run)
$costs.Add($root)
Assert-Equal ($result.Invoke($run, @())) 'failed_after_payment' 'payment moved resources without engine commit'
$costType.GetField('Committed').SetValue($root, $true)
$costType.GetField('Finished').SetValue($root, $true)
$settlementType.GetField('actual', $all).SetValue($run, 'fixture')
$settlementType.GetField('effectFinished', $all).SetValue($run, $true)
Assert-Equal ($result.Invoke($run, @())) 'evidence_missing' 'missing queue completion'
$settlementType.GetField('queueFinished', $all).SetValue($run, $true)
$costType.GetField('Parts').SetValue($root, [string[]]@('Stock','RestSelf'))
$costType.GetField('Rested').SetValue($root, 1)
$costType.GetField('ExpectedRest').SetValue($root, 1)
$settlementType.GetField('brdOrdinal', $all).SetValue($run, 2)
$settlementType.GetField('sourceRested', $all).SetValue($run, $true)
$settlementType.GetField('brainstormCount', $all).SetValue($run, 4)
$settlementType.GetField('brainstormFlips', $all).SetValue($run, 4)
$settlementType.GetField('brainstormHits', $all).SetValue($run, 0)

Assert-Equal ($result.Invoke($run, @())) 'settled' 'independent payment, effect exit and queue evidence'
$lines.Add('PayCost fixture')
$settlementType.GetField('brdOrdinal', $all).SetValue($run, 1)
$costType.GetField('Parts').SetValue($root, [string[]]@('Stock'))
foreach ($field in @('StockPaid','ExpectedStock','Rested','ExpectedRest')) {
    $costType.GetField($field).SetValue($root, 0)
}
Assert-Equal ($result.Invoke($run, @())) 'evidence_missing' 'optional payment choice not observed'
$settlementType.GetField('optionalAnswer', $all).SetValue($run, $false)
Assert-Equal ($result.Invoke($run, @())) 'declined' 'observed refusal without nested payment'
$settlementType.GetField('pendingIterators', $all).SetValue($run, 1)
Assert-Equal ($result.Invoke($run, @())) 'evidence_missing' 'pending child prevents settlement'
$costType.GetField('StockPaid').SetValue($root, 1)
$settlementType.GetField('faulted', $all).SetValue($run, $true)
Assert-Equal ($result.Invoke($run, @())) 'failed_after_payment' 'effect fault after observed payment'
