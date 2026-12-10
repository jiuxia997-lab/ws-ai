function Resolve-NativeProbeDirectory {
    param([string]$Path, [switch]$NewDirectory)

    if ($Path -notmatch '^[A-Za-z]:[\\/]' -or $Path.Substring(2) -match '[<>:"|?*\x00-\x1F]') {
        throw 'Use an absolute path on a local Windows drive.'
    }
    foreach ($part in ($Path.Substring(3) -split '[\\/]')) {
        if ($part -and $part -notin @('.', '..') -and ($part -match '[. ]$' -or
            $part -match '^(CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])(\.|$)')) {
            throw "Ambiguous Windows path segment: $part"
        }
    }
    $resolved = [IO.Path]::GetFullPath($Path)
    $volume = [IO.Path]::GetPathRoot($resolved)
    if ([IO.DriveInfo]::new($volume).DriveType -eq [IO.DriveType]::Network) {
        throw 'Network drives are not supported for native probes.'
    }
    if ($resolved -ne $volume) { $resolved = $resolved.TrimEnd('\') }
    $cursor = $resolved
    while ($cursor) {
        $item = Get-Item -LiteralPath $cursor -Force -ErrorAction SilentlyContinue
        if ($item) {
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Reparse point is not allowed: $cursor"
            }
            if (!$item.PSIsContainer) { throw "Not a directory: $cursor" }
            if ($NewDirectory -and $cursor -eq $resolved) { throw "Output already exists: $resolved" }
        } elseif (!$NewDirectory -or $cursor -ne $resolved) {
            throw "Directory does not exist: $cursor"
        }
        $cursor = [IO.Path]::GetDirectoryName($cursor)
    }
    return $resolved
}

function Get-NativeProbePaths {
    param([string]$IsolationRoot, [string]$SourceClient, [string]$Client, [string]$Output)

    $root = Resolve-NativeProbeDirectory $IsolationRoot
    $source = Resolve-NativeProbeDirectory $SourceClient
    $game = Resolve-NativeProbeDirectory $Client
    $out = Resolve-NativeProbeDirectory $Output -NewDirectory
    if ($root -eq [IO.Path]::GetPathRoot($root)) { throw 'Use a dedicated isolation directory, not a drive root.' }
    if ($source -eq [IO.Path]::GetPathRoot($source)) { throw 'SourceClient must be a client directory.' }
    if ($root -eq $source -or $root.StartsWith("$source\", [StringComparison]::OrdinalIgnoreCase) -or
        $source.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The isolation root and source client must be separate directory trees.'
    }
    if ([IO.Path]::GetDirectoryName($game) -ne $root -or
        [IO.Path]::GetDirectoryName($out) -ne $root) {
        throw 'Client and new Output must be separate direct children of IsolationRoot.'
    }
    return @{Client=$game; Output=$out}
}
