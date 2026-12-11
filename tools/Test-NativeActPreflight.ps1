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
