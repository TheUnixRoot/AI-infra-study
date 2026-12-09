param([string]$Tanda, [string]$Op)
$ErrorActionPreference = "Continue"
$f = "C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1"
foreach ($l in Get-Content $f) { if ($l -match '^\$env:(SCW_[A-Z_]+)\s*=\s*["'']([^"'']+)["'']') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") } }
$d = "D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp"
$env:TMP = $d; $env:TEMP = $d; $env:TMPDIR = $d
$env:PYTHONUTF8 = "1"; $env:CHECKPOINT_DISABLE = "1"
Set-Location D:\APPS\AI-infra-study\infra\scaleway-train
switch ($Op) {
  "Stage"    { .\run.ps1 -Job klqat -Stage -Tanda $Tanda -Yes }
  "Plan"     { .\run.ps1 -Job klqat -Plan -Tanda $Tanda }
  "Fetch"    { .\run.ps1 -Job klqat -Fetch -Tanda $Tanda }
  "FetchAll" { .\run.ps1 -Job klqat -Fetch -All -Tanda $Tanda }
  "Verify"   { .\verify_outputs.ps1 -Tanda $Tanda }
  "Status"   { .\run.ps1 -Job klqat -Status -Tanda $Tanda }
  "Destroy"  { .\run.ps1 -Job klqat -Destroy -Yes -Tanda $Tanda }
  "DestroyKeep" { .\run.ps1 -Job klqat -Destroy -KeepBucket -Yes -Tanda $Tanda }
  "Purge"    { .\run.ps1 -Job klqat -Destroy -PurgeBucket -Yes -Tanda $Tanda }
  "Servers"  { .\run.ps1 -Verify }
  "ClearOut" { .\run.ps1 -Job klqat -ClearOut -Tanda $Tanda }
  "Up"       { .\run.ps1 -Job klqat -Up -Tanda $Tanda -Zone fr-par-2 -Yes }
}
"[run_job] $Op $Tanda rc=$LASTEXITCODE"
