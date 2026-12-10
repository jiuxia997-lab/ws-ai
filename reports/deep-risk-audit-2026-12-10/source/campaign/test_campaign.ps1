# Exercise the real campaign functions without starting a training campaign.
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$pythonExe = (Get-Command $Python -CommandType Application | Select-Object -First 1).Source
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path (Split-Path -Parent $PSScriptRoot) 'Run-CH07Campaign.ps1'), [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw 'Campaign syntax errors' }
foreach ($name in @('Invoke-PythonLog', 'Read-Evaluation')) {
    $node = $ast.Find({ param($candidate)
        $candidate -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $candidate.Name -eq $name
    }, $true)
    if (!$node) { throw "Missing function $name" }
    . ([scriptblock]::Create($node.Extent.Text))
}
$testRoot = Join-Path ([IO.Path]::GetTempPath()) ('ws-campaign-checks-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $testRoot | Out-Null
$child = Join-Path $testRoot 'child with spaces.py'
@'
import json
import sys
print(json.dumps(sys.argv[1:]))
print("ordinary diagnostic on stderr", file=sys.stderr)
if "fail" in sys.argv:
    raise SystemExit(3)
'@ | Set-Content -LiteralPath $child -Encoding UTF8
$log = Join-Path $testRoot 'child.log'
$checks = 0
Invoke-PythonLog $log @($child, 'ok')
if (!(Get-Content -LiteralPath "$log.stderr" -Raw).Contains('ordinary diagnostic')) { throw 'stderr missing' }
$checks++
$failed = $false
try { Invoke-PythonLog $log @($child, 'fail') } catch { $failed = $_.Exception.Message.Contains('exit code 3') }
if (!$failed) { throw 'Nonzero Python exit was accepted' }
$checks++
$unicode = [string][char]0x4e2d + [char]0x6587
$values = @('', 'space argument', 'a"b', 'trailing\', $unicode)
Invoke-PythonLog $log (@($child) + $values)
$actual = Get-Content -LiteralPath $log -Raw -Encoding UTF8 | ConvertFrom-Json
if ($actual.Count -ne $values.Count) { throw 'Native argument count changed' }
for ($i = 0; $i -lt $values.Count; $i++) {
    if ($actual[$i] -cne $values[$i]) { throw "Native argument $i changed" }
}
$checks++
$fixture = Join-Path $testRoot 'evaluation.json'
$valid = @{ games = 64; timeouts = 0; matchups = @(1..16); first_seat_wins = 32; second_seat_wins = 32;
    rule_gaps = @{}; unexpanded_card_macros = @{} }
$valid | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $fixture -Encoding UTF8
$null = Read-Evaluation $fixture
$checks++
foreach ($field in @('rule_gaps', 'unexpanded_card_macros')) {
    $bad = $valid.Clone()
    $bad[$field] = @{ unknown = 1 }
    $bad | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $fixture -Encoding UTF8
    $failed = $false
    try { $null = Read-Evaluation $fixture } catch { $failed = $_.Exception.Message.Contains('rule audits') }
    if (!$failed) { throw "Nonempty $field was accepted" }
    $checks++
}
Write-Output "$checks campaign checks passed; logs: $testRoot"
