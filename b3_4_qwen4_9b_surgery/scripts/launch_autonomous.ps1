$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$StateDir = Join-Path $RepoRoot "b3_4_qwen4_9b_surgery\.sonnet_room"
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null

$hf = [Environment]::GetEnvironmentVariable("HF_TOKEN", "User")
if ($hf) { $env:HF_TOKEN = $hf }

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Runner = Join-Path $RepoRoot "b3_4_qwen4_9b_surgery\scripts\sonnet_room_runner.py"
$OutLog = Join-Path $StateDir "autonomous_run.log"
$ErrLog = Join-Path $StateDir "autonomous_err.log"
$PidFile = Join-Path $StateDir "runner.pid"

$proc = Start-Process -FilePath $Py `
    -ArgumentList @("-u", $Runner, "--milestones", "M1", "M2", "M3", "M4", "--max-eur", "30.0") `
    -WorkingDirectory $RepoRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru

$proc.Id | Out-File -FilePath $PidFile -Encoding ascii -NoNewline
Write-Output ("Launched autonomous Sonnet chatroom PID=" + $proc.Id + " (max_eur=30.0, milestones=M1..M4)")
Write-Output ("Logs: " + $OutLog)
