param([string]$Which, [string]$Prefix = "")
$ErrorActionPreference = "Continue"
$f = "C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1"
foreach ($l in Get-Content $f) { if ($l -match '^\$env:(SCW_[A-Z_]+)\s*=\s*["'']([^"'']+)["'']') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") } }
$d = "D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp"
$env:TMP = $d; $env:TEMP = $d; $env:TMPDIR = $d; $env:PYTHONUTF8 = "1"
$root = "D:\APPS\AI-infra-study\infra\scaleway-train"
if ($Which -eq "4b") { $sp = Join-Path $root "terraform.tfstate" } else { $sp = Join-Path $root "terraform.tfstate.d\moegemma4\terraform.tfstate" }
$st = Get-Content $sp -Raw | ConvertFrom-Json
$b = @($st.resources | Where-Object { $_.type -eq "scaleway_object_bucket" }) | Select-Object -First 1
$p = @($st.resources | Where-Object { $_.type -eq "scaleway_account_project" }) | Select-Object -First 1
if (-not $b) { "SIN BUCKET en el state ($Which)"; exit 0 }
$bn = [string]$b.instances[0].attributes.name; $rg = [string]$b.instances[0].attributes.region; $pid2 = [string]$p.instances[0].attributes.id
$env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$pid2"; $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY; $env:AWS_DEFAULT_REGION = $rg
"bucket=$bn region=$rg"
aws s3 ls "s3://$bn/$Prefix" --recursive --human-readable --summarize --endpoint-url "https://s3.$rg.scw.cloud" 2>&1 | Select-Object -Last 60
