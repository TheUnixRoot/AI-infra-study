$ErrorActionPreference = "Continue"
$f = "C:\Users\juanp\AppData\Local\Temp\claude\3bc6f55a3bae512a\d1c6cd4f-50aa-5149-8826-dc9ea49c1586\scratchpad\chk.ps1"
foreach ($l in Get-Content $f) { if ($l -match '^\$env:(SCW_[A-Z_]+)\s*=\s*["'']([^"'']+)["'']') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") } }
$d = "D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp"; $env:TMP = $d; $env:TEMP = $d; $env:TMPDIR = $d
$H = @{ "X-Auth-Token" = $env:SCW_SECRET_KEY }
function Get-Api($u) { try { return Invoke-RestMethod -Uri $u -Headers $H -TimeoutSec 60 } catch { return $null } }
$org = $env:SCW_DEFAULT_ORGANIZATION_ID
if (-not $org) { $org = $env:SCW_ORGANIZATION_ID }
$out = [ordered]@{}
$pr = Get-Api "https://api.scaleway.com/account/v3/projects?organization_id=$org&page_size=100"
$out.projects = @($pr.projects | ForEach-Object { $_.name })
$out.projects_aiinfra = @($pr.projects | Where-Object { $_.name -like "aiinfra-*" } | ForEach-Object { $_.name }).Count
$srv = 0; $vol = 0; $blk = 0; $ips = 0
foreach ($z in @("fr-par-1", "fr-par-2", "fr-par-3")) {
  $s = Get-Api "https://api.scaleway.com/instance/v1/zones/$z/servers?per_page=100"; $srv += @($s.servers).Count
  $v = Get-Api "https://api.scaleway.com/instance/v1/zones/$z/volumes?per_page=100"; $vol += @($v.volumes).Count
  $b = Get-Api "https://api.scaleway.com/block/v1/zones/$z/volumes?per_page=100"; if ($b) { $blk += @($b.volumes).Count } else { $b2 = Get-Api "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?per_page=100"; $blk += @($b2.volumes).Count }
  $i = Get-Api "https://api.scaleway.com/instance/v1/zones/$z/ips?per_page=100"; $ips += @($i.ips).Count
}
$out.servidores = $srv; $out.volumenes_instance = $vol; $out.volumenes_block = $blk; $out.ips = $ips
# buckets del proyecto por defecto (la clave sin @proyecto)
$env:AWS_ACCESS_KEY_ID = $env:SCW_ACCESS_KEY; $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY; $env:AWS_DEFAULT_REGION = "fr-par"
$bk = @(aws s3 ls --endpoint-url https://s3.fr-par.scw.cloud 2>$null)
$out.buckets_proyecto_por_defecto = $bk.Count
$out | ConvertTo-Json -Compress
