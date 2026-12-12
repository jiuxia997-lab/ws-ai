# Read-only checks for the unified development checkout.
param(
    [string]$BaselineManifest = 'reports\native-replay-stage-level-2026-12-10\baseline\manifest.json',
    [string]$LegacyAlias
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$git = (Get-Command git -CommandType Application -ErrorAction Stop).Path
$script:warnings = 0
function Ok([string]$message) { Write-Host ('PASS ' + $message) -ForegroundColor Green }
function Warn([string]$message) { Write-Host ('WARN ' + $message) -ForegroundColor Yellow; $script:warnings++ }
function Section([string]$message) { Write-Host "`n$message" }

Section '1. Repository'
$top = & $git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0 -or [IO.Path]::GetFullPath($top).TrimEnd('\') -ne $root.TrimEnd('\')) { throw 'Wrong Git root' }
Write-Host ('Root ' + $top)
Write-Host ('Branch ' + (& $git branch --show-current))
Write-Host ('HEAD ' + (& $git log -1 --oneline))
$dirty = @(& $git status --porcelain)
if ($dirty.Count) { Warn ("Uncommitted paths: $($dirty.Count)") } else { Ok 'Working tree clean' }
$mainCounts = & $git rev-list --left-right --count main...origin/main
if ($LASTEXITCODE -ne 0) { Warn 'Cannot compare main with origin/main' }
elseif ($mainCounts.Trim() -match '^0\s+0$') { Ok 'Local main matches fetched origin/main' }
else { Warn ("main versus fetched origin/main (ahead behind): $mainCounts") }

Section '2. Engine locations and fingerprints (relative-path scheme v2)'
foreach ($relative in @('trainer\sim')) {
    $dir = Join-Path $root $relative
    if (!(Test-Path -LiteralPath $dir)) { Warn ("Missing $relative"); continue }
    $files = @(Get-ChildItem -LiteralPath $dir -Filter '*.py' -File -Recurse | Sort-Object FullName)
    $lines = $files | ForEach-Object { $_.FullName.Substring($dir.Length+1).Replace('\','/') + '|' + (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(($lines -join "`n")))).Replace('-','').ToLower() } finally { $sha.Dispose() }
    $role = if ($relative -eq 'trainer\sim') { 'ACTIVE' } else { 'ARCHIVE' }
    Write-Host ("$role $relative files=$($files.Count) sha256=$hash")
}
foreach ($legacy in @('sim','fixed_engine','emilia_selfplay')) {
    if (Test-Path -LiteralPath (Join-Path $root $legacy)) { Warn ("Removed legacy copy reappeared: $legacy") }
}

Section '3. Decks versus training manifest'
$manifestPath = Join-Path $root 'reports\ch07-final-rules-campaign-2026-12-09\manifest.json'
if (Test-Path -LiteralPath $manifestPath) {
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($deck in $manifest.deck_sha256) {
        $file = Join-Path $root ('decks\ch07\' + $deck.deck + '.txt')
        if ((Test-Path -LiteralPath $file) -and (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -eq $deck.sha256) { Ok ("Deck $($deck.deck)") }
        else { Warn ("Deck mismatch: $($deck.deck)") }
    }
} else { Warn 'Training manifest missing' }

if ($LegacyAlias) {
    Section '4. Original entry points to this checkout'
    if (Test-Path -LiteralPath $LegacyAlias) {
        $alias = Get-Item -LiteralPath $LegacyAlias
        $aliasRoot = & $git -C $LegacyAlias rev-parse --show-toplevel
        if ($alias.LinkType -eq 'Junction' -and $alias.Target -eq $root -and $LASTEXITCODE -eq 0 -and [IO.Path]::GetFullPath($aliasRoot).TrimEnd('\') -eq $root.TrimEnd('\')) {
            Ok 'Junction target and Git root agree'
        } else { Warn 'Original entry is a separate copy or resolves to a different Git root' }
    } else { Warn 'Specified legacy entry is absent' }
}

Section '5. Frozen baseline source hashes'
$baselinePath = if ([IO.Path]::IsPathRooted($BaselineManifest)) { $BaselineManifest } else { Join-Path $root $BaselineManifest }
if (Test-Path -LiteralPath $baselinePath) {
    $baseline = Get-Content -LiteralPath $baselinePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $mismatch = 0
    $frozenMismatch = 0
    foreach ($entry in $baseline.source_sha256.PSObject.Properties) {
        $file = [IO.Path]::GetFullPath((Join-Path $root $entry.Name))
        if (!$file.StartsWith($root.TrimEnd('\')+'\')) { throw 'Unexpected baseline path' }
        if (!(Test-Path -LiteralPath $file) -or (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.Value) { $mismatch++ }
        $frozenRoot = Join-Path (Split-Path -Parent $baselinePath) 'source'
        $frozen = [IO.Path]::GetFullPath((Join-Path $frozenRoot $entry.Name))
        if (!$frozen.StartsWith($frozenRoot.TrimEnd('\')+'\')) { throw 'Unexpected frozen source path' }
        if (!(Test-Path -LiteralPath $frozen) -or (Get-FileHash -LiteralPath $frozen -Algorithm SHA256).Hash -ne $entry.Value) { $frozenMismatch++ }
    }
    if ($frozenMismatch) { Warn ("Frozen baseline source damaged: $frozenMismatch files") }
    else { Ok 'Frozen baseline source intact' }
    if ($baseline.status -eq 'complete' -and !$mismatch) { Ok 'Baseline complete and current source hashes match' }
    else { Warn ("Baseline status=$($baseline.status), changed source files=$mismatch (re-evaluate after code changes)") }
} else { Warn 'Baseline manifest missing' }

Section '6. Development instructions'
$agents = Get-Content -LiteralPath (Join-Path $root 'AGENTS.md') -Raw -Encoding UTF8
if ($agents.Contains('trainer/sim/') -and $agents.Contains('Windows') -and $agents.Contains('EmiliaSelfPlay')) { Ok 'Unified development entry documented' }
else { Warn 'Development instructions need review' }

Section '7. Scheduled autosave'
if (Get-Command Get-ScheduledTask -ErrorAction SilentlyContinue) {
    $task = Get-ScheduledTask -TaskName 'WS-AI autosave' -ErrorAction SilentlyContinue
    if (!$task -or $task.State -eq 'Disabled') { Ok 'Scheduled autosave disabled or absent' }
    else { Warn 'WS-AI autosave is enabled; it can commit and push main' }
} else { Write-Host 'Scheduled task checks unavailable on this host' }

Section '8. Tracked file safety'
$unsafe = 0
foreach ($name in @(& $git -c core.quotePath=false ls-files)) {
    if ($name -match '(^|/)(data|__pycache__|\.tools|bin|obj|train_client[^/]*|Weiss Schwarz_Data)(/|$)|\.(exe|dll|pyc|pstats)$|\.pt\.lock$') {
        Warn ("Forbidden tracked path: $name"); $unsafe++
    }
    $tracked = Join-Path $root $name
    if ((Test-Path -LiteralPath $tracked -PathType Leaf) -and (Get-Item -LiteralPath $tracked).Length -gt 50MB) {
        Warn ("Tracked file exceeds 50 MB: $name"); $unsafe++
    }
}
if (!$unsafe) { Ok 'No forbidden or oversized tracked files' }
foreach ($name in @('trainer/data/probe.jsonl','.tools/probe.txt','train_client9/probe.txt','trainer/plugin/bin/probe.dll','Weiss Schwarz_Data/probe.txt','probe.exe','probe.pstats','trainer/models/probe.pt.lock')) {
    & $git check-ignore --no-index -q -- $name
    if ($LASTEXITCODE -ne 0) { Warn ("Missing ignore protection: $name") }
}
Write-Host ("`nWarnings: $script:warnings")
if ($script:warnings) { exit 1 }
