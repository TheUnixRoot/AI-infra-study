$ErrorActionPreference = "Continue"
$f = "C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1"
foreach ($l in Get-Content $f) { if ($l -match '^\$env:(SCW_[A-Z_]+)\s*=\s*["'']([^"'']+)["'']') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") } }
$d = "D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp"
$env:TMP = $d; $env:TEMP = $d; $env:TMPDIR = $d
Set-Location D:\APPS\AI-infra-study\infra\scaleway-train
.\preflight.ps1 -Types L40S-1-48G,L40S-2-48G,H100-1-80G -Zones fr-par-2,fr-par-1,pl-waw-2
