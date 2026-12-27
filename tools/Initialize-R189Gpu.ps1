[CmdletBinding()]
param(
    [string]$Destination = 'D:\temp\ws-d11-native-9bfda18\r189-b\venv-gpu',
    [string]$Python = 'python',
    [string]$Wheel
)
$ErrorActionPreference = 'Stop'
function Invoke-CheckedPython([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE)" }
}
$exe = Join-Path $Destination 'Scripts\python.exe'
if (Test-Path -LiteralPath $Destination) {
    if (!(Test-Path -LiteralPath (Join-Path $Destination 'pyvenv.cfg')) -or !(Test-Path -LiteralPath $exe)) {
        throw 'Existing path is not a venv'
    }
    Write-Host 'Existing venv: validation only'
} else {
    Invoke-CheckedPython $Python @('-B','-c','import sys; assert sys.version_info[:2] == (3,11) and sys.maxsize > 2**32')
    Invoke-CheckedPython $Python @('-B','-m','venv',$Destination)
    $install = @('-B','-m','pip','--isolated','install','--no-cache-dir','--only-binary=:all:')
    Invoke-CheckedPython $exe ($install + @('--index-url','https://pypi.org/simple','-r',"$PSScriptRoot\r189-requirements.txt"))
    $hash = '6a8508e286b91dfd4cd47a1063f62d8d303e7178426ffbff79f074ca822fd926'
    if ($Wheel) {
        if ((Get-FileHash -LiteralPath $Wheel -Algorithm SHA256).Hash -ne $hash) { throw 'Unexpected wheel' }
    } else {
        $Wheel = "https://download-r2.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp311-cp311-win_amd64.whl#sha256=$hash"
    }
    Invoke-CheckedPython $exe ($install + @('--no-index','--no-deps',$Wheel))
}
Invoke-CheckedPython $exe @('-B','-m','pip','check')
Invoke-CheckedPython $exe @('-B','-c','import torch,numpy; assert torch.__version__ == "2.15.0+cu132" and numpy.__version__ == "2.4.6"')
Invoke-CheckedPython $exe @('-B',"$PSScriptRoot\r189_device.py")
