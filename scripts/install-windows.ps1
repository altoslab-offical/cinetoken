<#
CineToken installer for Windows 10/11 (x64). Safe to re-run: every step skips what is already there.

  Double-click install-windows.cmd in the engine folder, or in PowerShell:
    powershell -ExecutionPolicy Bypass -File scripts\install-windows.ps1 [-Agents] [-NoModels]

Installs: uv (it brings its own Python 3.12, nothing system-wide), FFmpeg (winget), the engine into .venv,
Chromium for motion graphics (only if Google Chrome is missing), models + asset library (ct setup, ~460 MB).
-Agents also registers the MCP server and skills with Claude Code and Antigravity (backs up any JSON it edits).
winget may ask you to accept its terms the first time: that prompt is yours to answer.
#>
param([switch]$Agents, [switch]$NoModels)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"

function Step($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }
function Have($c) { [bool](Get-Command $c -ErrorAction SilentlyContinue) }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
  foreach ($d in @("$env:USERPROFILE\.local\bin", "$env:LOCALAPPDATA\Microsoft\WinGet\Links")) {
    if ((Test-Path $d) -and ($env:Path -notlike "*$d*")) { $env:Path += ";$d" }
  }
}

if (-not [Environment]::Is64BitOperatingSystem) { throw "CineToken needs 64-bit Windows" }
Refresh-Path

Step "uv (Python manager)"
if (-not (Have uv)) {
  if (-not (Have winget)) { throw "winget not found: install uv from https://docs.astral.sh/uv/getting-started/installation/ and re-run" }
  winget install --id astral-sh.uv -e
  Check "winget install uv"
  Refresh-Path
}
if (-not (Have uv)) { throw "uv is installed but not on PATH yet: open a new PowerShell window and re-run" }
uv --version

Step "FFmpeg"
if (-not (Have ffmpeg)) {
  winget install --id Gyan.FFmpeg -e
  Check "winget install FFmpeg"
  Refresh-Path
}
if (-not (Have ffmpeg)) { throw "FFmpeg is installed but not on PATH yet: open a new PowerShell window and re-run" }

Step "CineToken engine into .venv (Python 3.12, speech, voice and stem libraries: a few GB, first run takes a while)"
uv sync --all-extras --python 3.12
Check "uv sync"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Ct = Join-Path $Root ".venv\Scripts\ct.exe"

Step "Browser for motion graphics"
$chrome = @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
            "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
            "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ }
if ($chrome) { Write-Host "Google Chrome found: $($chrome[0])" }
else {
  & $Py -m playwright install chromium
  Check "playwright install chromium"
}

Step "Models and asset library (ct setup)"
if ($NoModels) { & $Ct setup --no-models } else { & $Ct setup }
$setupExit = $LASTEXITCODE

if ($Agents) {
  Step "Agent registration (Claude Code, Antigravity)"
  $skills = @("cinetoken-omni", "us-essay-scriptwriter", "humanizer-en-us", "contrarian-angle-lab", "brand-namer-us")
  if (Have claude) {
    claude mcp get cinetoken *> $null
    if ($LASTEXITCODE -ne 0) { claude mcp add --scope user cinetoken -- $Ct mcp; Check "claude mcp add" }
    else { Write-Host "claude: MCP server cinetoken already registered" }
  } else { Write-Host "claude CLI not found: projects made by 'ct init' still carry their own .mcp.json" }

  $dirs = @("$env:USERPROFILE\.claude\skills")
  if (Test-Path "$env:USERPROFILE\.agents\skills") { $dirs += "$env:USERPROFILE\.agents\skills" }
  foreach ($dir in $dirs) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($s in $skills) {
      $dst = Join-Path $dir $s
      if (Test-Path $dst) {
        $item = Get-Item $dst -Force
        if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { Write-Host "skip $dst (a real folder, not a link)"; continue }
        [IO.Directory]::Delete($dst)  # removes the old junction only, never its target
      }
      # A junction needs no admin rights or Developer Mode (a symlink would).
      New-Item -ItemType Junction -Path $dst -Target (Join-Path $Root "skills\$s") | Out-Null
      Write-Host "linked $dst"
    }
  }

  $ag = "$env:USERPROFILE\.gemini\antigravity"
  if (Test-Path $ag) {
    $cfg = Join-Path $ag "mcp_config.json"
    if (Test-Path $cfg) { Copy-Item $cfg "$cfg.bak.$([DateTimeOffset]::Now.ToUnixTimeSeconds())" }
    & $Py -X utf8 (Join-Path $Root "scripts\agent_mcp_config.py") $cfg $Ct
    Check "Antigravity MCP config"
  } else {
    Write-Host "Antigravity folder $ag not found: in Antigravity add an MCP server, command '$Ct', args ['mcp']"
  }
}

Write-Host ""
if ($setupExit -eq 0) {
  Write-Host "CineToken is ready. Engine: $Ct" -ForegroundColor Green
} else {
  Write-Host "Installed, but ct setup reported MISSING items above: fix those, then run: $Ct setup --check" -ForegroundColor Yellow
}
Write-Host "New project:  $Ct init <folder> --title `"My video`""
Write-Host "Agent guide:  $Root\docs\ANTIGRAVITY.md"
