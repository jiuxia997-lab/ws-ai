# Read-only checks for the unified development checkout.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$git = 'C:\Program Files\Git\cmd\git.exe'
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

Section '2. Engine locations and fingerprints (relative-path scheme v2)'
foreach ($relative in @('trainer\sim','fixed_engine\sim','sim','emilia_selfplay\trainer\sim')) {
    $dir = Join-Path $root $relative
    if (!(Test-Path -LiteralPath $dir)) { Warn ("Missing $relative"); continue }
    $files = @(Get-ChildItem -LiteralPath $dir -Filter '*.py' -File -Recurse | Sort-Object FullName)
    $lines = $files | ForEach-Object { $_.FullName.Substring($dir.Length+1).Replace('\','/') + '|' + (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(($lines -join "`n")))).Replace('-','').ToLower() } finally { $sha.Dispose() }
    $role = if ($relative -eq 'trainer\sim') { 'ACTIVE' } else { 'ARCHIVE' }
    Write-Host ("$role $relative files=$($files.Count) sha256=$hash")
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

Section '4. Original entry points to this checkout'
$aliasPath = 'D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay'
if (Test-Path -LiteralPath $aliasPath) {
    $alias = Get-Item -LiteralPath $aliasPath
    $aliasRoot = & $git -C $aliasPath rev-parse --show-toplevel
    if ($alias.LinkType -eq 'Junction' -and $alias.Target -eq $root -and $LASTEXITCODE -eq 0 -and [IO.Path]::GetFullPath($aliasRoot).TrimEnd('\') -eq $root.TrimEnd('\')) {
        Ok 'Junction target and Git root agree'
    } else { Warn 'Original entry is a separate copy or resolves to a different Git root' }
} else { Warn 'Original local entry is absent (canonical checkout remains usable)' }

Section '5. Frozen baseline source hashes'
$baselinePath = Join-Path $root 'reports\recovery-baseline-2026-12-10\manifest.json'
if (Test-Path -LiteralPath $baselinePath) {
    $baseline = Get-Content -LiteralPath $baselinePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $mismatch = 0
    foreach ($entry in $baseline.source_sha256.PSObject.Properties) {
        $file = [IO.Path]::GetFullPath((Join-Path $root $entry.Name))
        if (!$file.StartsWith($root.TrimEnd('\')+'\')) { throw 'Unexpected baseline path' }
        if (!(Test-Path -LiteralPath $file) -or (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.Value) { $mismatch++ }
    }
    if ($baseline.status -eq 'complete' -and !$mismatch) { Ok 'Baseline complete and current source hashes match' }
    else { Warn ("Baseline status=$($baseline.status), changed source files=$mismatch (re-evaluate after code changes)") }
} else { Warn 'Baseline manifest missing' }

Section '6. Development instructions'
$agents = Get-Content -LiteralPath (Join-Path $root 'AGENTS.md') -Raw -Encoding UTF8
if ($agents.Contains('trainer/sim/') -and $agents.Contains('目录联接')) { Ok 'Unified development entry documented' }
else { Warn 'Development instructions need review' }
Write-Host ("`nWarnings: $script:warnings")
