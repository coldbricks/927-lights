# Sets 927 Lights up after a restore, or on a new PC. Put the folder where you want it, then run in it:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
# Makes .venv, installs requirements.txt and puts both shortcuts back. Ctrl+Alt+A lives on the Start menu one.
param(
    [string]$Python = "python",
    [string]$StartMenu = [Environment]::GetFolderPath("Programs"),
    [string]$Hotkey = "Ctrl+Alt+A"
)
$ErrorActionPreference = "Stop"
$bin = Join-Path $PSScriptRoot ".venv\Scripts"

if (-not (Test-Path -LiteralPath "$bin\pythonw.exe")) {
    if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) { throw "Install Python 3.12 from python.org first." }
    & $Python -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE) { throw "Could not make .venv. Install Python 3.12 from python.org first." }
}
& "$bin\python.exe" -m pip install --quiet --disable-pip-version-check -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE) { throw "The packages did not install. The reason is above." }

$shell = New-Object -ComObject WScript.Shell
function Save-Link($Path, $Arguments, $Key, $About) {
    $link = $shell.CreateShortcut($Path)
    $link.TargetPath = "$bin\pythonw.exe"
    $link.Arguments = $Arguments
    $link.WorkingDirectory = $PSScriptRoot
    $link.IconLocation = "$env:SystemRoot\System32\imageres.dll,-1405"
    $link.Description = $About
    if ($Key) { $link.Hotkey = $Key }
    $link.Save()
}
Save-Link (Join-Path $StartMenu "927 Lights.lnk") "toggle.py" $Hotkey "927 Lights lights on / off"
Save-Link (Join-Path $PSScriptRoot "927 Lights.lnk") "engine.py --open" $null "927 Lights panel"
"927 Lights is set up. $Hotkey turns the lights on and off."
