# selfcheck.ps1 - 仓库 / 引擎 / 牌表 自检（人类复核用）
# 用法: powershell -ExecutionPolicy Bypass -File tools\selfcheck.ps1
# 输出每项 PASS / WARN，不改任何文件。

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$script:warn = 0
function Ok([string]$msg) { Write-Host ("PASS  " + $msg) -ForegroundColor Green }
function Warn([string]$msg) { Write-Host ("WARN  " + $msg) -ForegroundColor Yellow; $script:warn++ }
function Head([string]$msg) { Write-Host ""; Write-Host ("== " + $msg) -ForegroundColor Cyan }

function Find-Git {
    $c = Get-Command git -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = "C:\Program Files\Git\cmd\git.exe"
    if (Test-Path $p) { return $p }
    return $null
}
$git = Find-Git

Head "1. 仓库状态"
if (-not $git) {
    Warn "找不到 git，跳过仓库检查"
} else {
    $head = & $git log --oneline -1
    Write-Host ("       HEAD: " + $head)
    $ab = (& $git rev-list --left-right --count main...origin/main) -split '\s+'
    if ($ab[0] -eq "0" -and $ab[1] -eq "0") { Ok "main 与 origin/main 完全同步" }
    else { Warn ("本地 main 与 origin/main 不一致: ahead=" + $ab[0] + " behind=" + $ab[1]) }

    $dirty = & $git status --porcelain
    if (-not $dirty) { Ok "工作区干净" } else { Warn ("工作区有未提交改动: " + $dirty.Count + " 项") }

    $branches = & $git branch --format="%(refname:short)"
    if ($branches.Count -le 1) { Ok ("只有 main 一条本地分支") }
    else { Warn ("存在多余本地分支: " + ($branches -join ", ")) }
}

Head "2. 三份引擎代码指纹（.py 文件 SHA256 汇总）"
$engines = [ordered]@{
    "sim/ (归档)"                      = "sim"
    "fixed_engine/sim/ (我的分支)"      = "fixed_engine\sim"
    "emilia_selfplay/trainer/sim/ (你的快照)" = "emilia_selfplay\trainer\sim"
}
foreach ($name in $engines.Keys) {
    $dir = Join-Path $root $engines[$name]
    if (-not (Test-Path $dir)) { Warn ($name + " 不存在"); continue }
    $files = Get-ChildItem $dir -Filter *.py -File -Recurse | Sort-Object FullName
    $lines = $files | ForEach-Object { $_.Name + "|" + (Get-FileHash $_.FullName -Algorithm SHA256).Hash }
    $joined = ($lines -join "`n")
    $bytes = [Text.Encoding]::UTF8.GetBytes($joined)
    $sha = [Security.Cryptography.SHA256]::Create().ComputeHash($bytes)
    $fp = ([BitConverter]::ToString($sha) -replace '-','').Substring(0,16).ToLower()
    Write-Host ("      {0,-42} files={1,-3} fp={2}" -f $name, $files.Count, $fp)
}
Write-Host "      说明: 三个 fp 相同=代码一致；不同=存在多份互不相同的引擎（正是要你判定的点）"

Head "3. 牌表哈希 vs 训练 manifest"
$deckDir = Join-Path $root "decks\ch07"
$manifest = Join-Path $root "emilia_selfplay\reports\ch07-final-rules-campaign-2026-12-09\manifest.json"
if ((Test-Path $deckDir) -and (Test-Path $manifest)) {
    $m = Get-Content $manifest -Raw | ConvertFrom-Json
    $want = @{}
    foreach ($d in $m.deck_sha256) { $want[$d.deck] = $d.sha256.ToUpper() }
    foreach ($f in (Get-ChildItem $deckDir -Filter *.txt)) {
        $name = [IO.Path]::GetFileNameWithoutExtension($f.Name)
        $got = (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToUpper()
        if (-not $want.ContainsKey($name)) { Warn ("牌表 " + $name + " 不在 manifest 里") }
        elseif ($want[$name] -eq $got) { Ok ("牌表 " + $name + " 与训练时一致") }
        else { Warn ("牌表 " + $name + " 与训练时不一致") }
    }
} else {
    Warn "找不到 decks\ch07 或 manifest.json"
}

Head "4. 仓库快照 vs 你的活目录（漂移清单）"
$snap = Join-Path $root "emilia_selfplay"
$live = "D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay"
if (-not (Test-Path $snap)) { Warn "仓库里没有 emilia_selfplay 快照" }
elseif (-not (Test-Path $live)) { Warn ("找不到你的活目录: " + $live) }
else {
    $a = @{}; Get-ChildItem $snap -Recurse -File | Where-Object { $_.FullName -notmatch '__pycache__|\.pyc$|\.pstats$|\.log$|README\.md$' } | ForEach-Object { $a[$_.FullName.Substring($snap.Length+1)] = (Get-FileHash $_.FullName).Hash }
    $b = @{}; Get-ChildItem $live -Recurse -File | Where-Object { $_.FullName -notmatch '__pycache__|\.pyc$|\.pstats$|\.log$|README\.md$' } | ForEach-Object { $b[$_.FullName.Substring($live.Length+1)] = (Get-FileHash $_.FullName).Hash }
    $onlyLive = @($b.Keys | Where-Object { -not $a.ContainsKey($_) -and $_ -notmatch '__pycache__|\.pyc$' })
    $onlySnap = @($a.Keys | Where-Object { -not $b.ContainsKey($_) })
    $changed  = @($b.Keys | Where-Object { $a.ContainsKey($_) -and $a[$_] -ne $b[$_] })
    Write-Host ("      快照文件: " + $a.Count + "   活目录文件: " + $b.Count)
    Write-Host ("      活目录新增/修改: " + $onlyLive.Count + "   快照独有: " + $onlySnap.Count + "   内容不同: " + $changed.Count)
    if ($onlyLive.Count -eq 0 -and $onlySnap.Count -eq 0 -and $changed.Count -eq 0) { Ok "快照与活目录逐字节一致" }
    else {
        Warn "快照已与你当前工作不同（下面各列前 10 条，完整清单可再跑一次输出到文件）"
        $onlyLive | Select-Object -First 10 | ForEach-Object { Write-Host ("        + " + $_) }
        $changed  | Select-Object -First 10 | ForEach-Object { Write-Host ("        ~ " + $_) }
        $onlySnap | Select-Object -First 10 | ForEach-Object { Write-Host ("        - " + $_) }
    }
}

Head "5. 我在 fixed_engine/ 上的提交（可逐条 revert）"
if ($git) {
    $lead = & $git log --no-merges --pretty="%h %s" -- fixed_engine
    if ($lead) { $lead | ForEach-Object { Write-Host ("      " + $_) } } else { Ok "无" }
}

Head "6. AGENTS.md 里的权威声明"
$agents = Join-Path $root "AGENTS.md"
if (Test-Path $agents) {
    $c = Get-Content $agents -Raw -Encoding UTF8
    if ($c -match "权威声明") { Ok "AGENTS.md 已包含权威声明" } else { Warn "AGENTS.md 缺少权威声明" }
    if ($c -match "禁止在.*fixed_engine") { Ok "已写明禁止在 fixed_engine 上开发" } else { Warn "未写明 fixed_engine 只读" }
}

Write-Host ""
if ($script:warn -eq 0) { Write-Host "结论: 全部 PASS" -ForegroundColor Green }
else { Write-Host ("结论: " + $script:warn + " 项 WARN，请按 RECOVERY.md 第 4.3 节逐项判定") -ForegroundColor Yellow }
