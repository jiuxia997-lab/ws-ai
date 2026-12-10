[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'NativeProbePaths.ps1')

function Assert-Rejected {
    param([string]$Name, [string]$Message, [scriptblock]$Action)
    try { $null = & $Action } catch {
        if ($_.Exception.Message -notlike "*$Message*") { throw }
        Write-Output "PASS $Name"
        return
    }
    throw "Expected rejection: $Name"
}

$temp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$base = Join-Path $temp ('ws-probe-paths-' + [Guid]::NewGuid().ToString('N'))
$root = "$base\isolation root"
$source = "$base\source"
$client = "$root\client"
$out = "$root\result"
$link = "$root\junction"
try {
    foreach ($folder in @($client, $source, "$root\existing", "$base\isolation root-sibling\client", "$source\inside\client")) {
        New-Item -ItemType Directory -Path $folder | Out-Null
    }
    $paths = Get-NativeProbePaths $root $source "$client\." "$root\sub\..\result"
    if ($paths.Client -ne $client -or $paths.Output -ne $out -or (Test-Path -LiteralPath $out)) {
        throw 'Expected normalized paths and no filesystem writes by validation.'
    }
    Write-Output 'PASS normalizes paths with spaces and leaves output uncreated'

    Assert-Rejected 'original client' 'direct children' { Get-NativeProbePaths $root $source $source $out }
    Assert-Rejected 'isolation root contains source' 'separate directory trees' {
        Get-NativeProbePaths $base $source $client "$base\output"
    }
    Assert-Rejected 'root under original' 'separate directory trees' {
        Get-NativeProbePaths "$source\inside" $source "$source\inside\client" "$source\inside\output"
    }
    Assert-Rejected 'similar prefix' 'direct children' {
        Get-NativeProbePaths $root $source "$base\isolation root-sibling\client" $out
    }
    Assert-Rejected 'output traversal' 'direct children' {
        Get-NativeProbePaths $root $source $client "$root\..\output"
    }
    Assert-Rejected 'existing output' 'Output already exists' {
        Get-NativeProbePaths $root $source $client "$root\existing"
    }
    Assert-Rejected 'output equals client' 'Output already exists' {
        Get-NativeProbePaths $root $source $client $client
    }
    Assert-Rejected 'relative path' 'absolute path' { Get-NativeProbePaths $root $source 'client' $out }
    Assert-Rejected 'UNC path' 'absolute path' { Get-NativeProbePaths $root $source '\\localhost\client' $out }
    Assert-Rejected 'alternate data stream' 'absolute path' {
        Get-NativeProbePaths $root $source $client ($out + ':stream')
    }
    Assert-Rejected 'ambiguous Windows segment' 'Ambiguous Windows path' {
        Get-NativeProbePaths $root $source "$client." $out
    }
    New-Item -ItemType Junction -Path $link -Target $source | Out-Null
    Assert-Rejected 'junction client' 'Reparse point' { Get-NativeProbePaths $root $source $link $out }
} finally {
    if (Test-Path -LiteralPath $link) { [IO.Directory]::Delete($link, $false) }
    if (Test-Path -LiteralPath $base) {
        $actual = (Resolve-Path -LiteralPath $base).Path
        if ($actual -ne $base -or [IO.Path]::GetDirectoryName($actual) -ne $temp.TrimEnd('\') -or
            (Get-ChildItem -LiteralPath $base -Force -Recurse -Attributes ReparsePoint)) {
            throw "Unsafe test cleanup: $base"
        }
        Remove-Item -LiteralPath $base -Recurse -Force
    }
}
