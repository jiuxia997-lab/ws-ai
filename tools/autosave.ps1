# WS-AI autosave: commit and push the trainer repo on a schedule.
# Registered as scheduled task "WS-AI autosave" (every 5 minutes).
# Safe to run manually: exits immediately when there is nothing to save.
$ErrorActionPreference = 'Continue'
$repo = 'D:\Weiss Schwarz CH-0.6\trainer'
$log  = 'D:\Weiss Schwarz CH-0.6\.tools\autosave.log'
$git  = 'C:\Program Files\Git\cmd\git.exe'
$ts   = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'

function Write-Log([string]$m) {
    try { "$ts  $m" | Add-Content -Path $log -Encoding utf8 } catch { }
}

# Keep the log small.
try {
    if ((Test-Path $log) -and (Get-Item $log).Length -gt 1MB) {
        $tail = Get-Content $log -Tail 200
        Set-Content -Path $log -Value $tail -Encoding utf8
    }
} catch { }

# Never pop credential dialogs; fail fast and log instead of hanging.
$env:GIT_TERMINAL_PROMPT = '0'
$env:GCM_INTERACTIVE = 'never'

try {
    if (-not (Test-Path (Join-Path $repo '.git'))) { Write-Log 'skip: .git not found'; exit 0 }
    Set-Location $repo

    # Do not interrupt an in-progress git operation.
    foreach ($marker in @('rebase-merge', 'rebase-apply', 'MERGE_HEAD', 'CHERRY_PICK_HEAD')) {
        if (Test-Path (Join-Path $repo ".git\$marker")) { Write-Log "skip: git operation in progress ($marker)"; exit 0 }
    }

    # Recover from a stale index.lock (older than 10 minutes).
    $lock = Join-Path $repo '.git\index.lock'
    if (Test-Path $lock) {
        if (((Get-Date) - (Get-Item $lock).LastWriteTime).TotalMinutes -gt 10) {
            Remove-Item $lock -Force -ErrorAction SilentlyContinue
            Write-Log 'removed stale index.lock'
        } else {
            Write-Log 'skip: index.lock held by another process'
            exit 0
        }
    }

    $branch = (& $git rev-parse --abbrev-ref HEAD 2>$null)
    $branch = if ($null -eq $branch) { '' } else { ([string]$branch).Trim() }
    if ([string]::IsNullOrWhiteSpace($branch) -or $branch -eq 'HEAD') { Write-Log 'skip: detached HEAD'; exit 0 }

    $changes = @(& $git status --porcelain 2>$null)
    if ($changes.Count -eq 0) { exit 0 }

    $null = & $git add -A 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Log 'git add failed'; exit 1 }

    $staged = @(& $git diff --cached --name-only 2>$null)
    if ($staged.Count -eq 0) { Write-Log 'skip: nothing staged (all ignored)'; exit 0 }

    $summary = ($staged | Select-Object -First 3) -join ', '
    if ($staged.Count -gt 3) { $summary += " (+$($staged.Count - 3) more)" }

    $null = & $git commit -q -m "autosave: $ts ($summary)" 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Log 'git commit failed'; exit 1 }

    $push = & $git push -q origin $branch 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Log "committed locally on $branch but push failed: $push"
        exit 1
    }
    Write-Log "saved and pushed [$branch] $($staged.Count) file(s): $summary"
} catch {
    Write-Log "ERROR: $($_.Exception.Message)"
    exit 1
}
