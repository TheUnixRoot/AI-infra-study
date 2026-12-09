$f = "C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1"
foreach ($l in Get-Content $f) { if ($l -match '^\$env:(SCW_[A-Z_]+)\s*=\s*["'']([^"'']+)["'']') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") } }
$d = "D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp"; $env:TMP=$d;$env:TEMP=$d;$env:TMPDIR=$d;$env:PYTHONUTF8="1"
$st = Get-Content "D:\APPS\AI-infra-study\infra\scaleway-train\terraform.tfstate.d\moegemma4\terraform.tfstate" -Raw | ConvertFrom-Json
$b = @($st.resources | Where-Object { $_.type -eq "scaleway_object_bucket" })[0].instances[0].attributes.name
$p = @($st.resources | Where-Object { $_.type -eq "scaleway_account_project" })[0].instances[0].attributes.id
$env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$p"; $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY; $env:AWS_DEFAULT_REGION = "fr-par"
$dst = "$d\t0_small"; New-Item -ItemType Directory -Force $dst | Out-Null
aws s3 cp "s3://$b/out/moegemma4/klqat/" $dst --recursive --exclude "*" --include "*.json" --include "*.jsonl" --exclude "plans/*" --exclude "K*/pruned/*" --exclude "cache/*" --endpoint-url "https://s3.fr-par.scw.cloud" --only-show-errors
aws s3 cp "s3://$b/out/moegemma4/run.log" "$dst\run.log" --endpoint-url "https://s3.fr-par.scw.cloud" --only-show-errors
aws s3 cp "s3://$b/out/moegemma4/timings.jsonl" "$dst\timings.jsonl" --endpoint-url "https://s3.fr-par.scw.cloud" --only-show-errors
"ok"
