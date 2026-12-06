# Un vistazo al stock y la cuota de GPU de Scaleway ANTES de aplicar. No espera, no aplica, no gasta.
# "available" o "scarce" = se puede crear; "shortage" = no. Una organizacion nueva tiene cuota 0 en toda GPU.
#
#   powershell -File preflight.ps1 [-Types L4-1-24G,L40S-1-48G,H100-1-80G] [-Zones fr-par-1,fr-par-2,pl-waw-2]
#
# Credenciales del entorno (SCW_SECRET_KEY, SCW_DEFAULT_ORGANIZATION_ID) o de un fichero indicado en -EnvFile /
# $env:SCW_ENV_FILE (solo se leen lineas SCW_*; nunca se imprimen).
param(
  [string[]]$Types = @("L4-1-24G", "L40S-1-48G", "H100-1-80G"),
  [string[]]$Zones = @("fr-par-2", "fr-par-1", "pl-waw-2"),
  [string]$EnvFile = $env:SCW_ENV_FILE
)
$ErrorActionPreference = "Stop"
if (-not $env:SCW_SECRET_KEY -and $EnvFile -and (Test-Path $EnvFile)) {
  foreach ($line in Get-Content $EnvFile) {
    if ($line -match '^(SCW_[A-Z_]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim().Trim('"'), "Process") }
  }
}
if (-not $env:SCW_SECRET_KEY) { throw "SCW_SECRET_KEY no definida (entorno o -EnvFile / SCW_ENV_FILE)" }
$headers = @{ "X-Auth-Token" = $env:SCW_SECRET_KEY }
$quota = @{}
for ($p = 1; $p -le 10; $p++) {
  $r = Invoke-RestMethod -Uri "https://api.scaleway.com/iam/v1alpha1/quota?organization_id=$($env:SCW_DEFAULT_ORGANIZATION_ID)&page_size=100&page=$p" -Headers $headers
  foreach ($q in $r.quota) { foreach ($l in $q.limits) { $quota["$($q.name)|$($l.zone)"] = $(if ($l.unlimited) { 999 } else { [int]$l.limit }) } }
  if ($r.quota.Count -lt 100) { break }
}
$found = @()
foreach ($type in $Types) {
  foreach ($zone in $Zones) {
    try { $a = (Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$zone/products/servers/availability" -Headers $headers).servers.$type.availability } catch { $a = "n/a" }
    if (-not $a) { $a = "not offered" }
    $q = $quota["cp_servers_type_$($type -replace '-', '_')|$zone"]
    "{0,-12} {1,-10} {2,-12} cuota {3}" -f $type, $zone, $a, $(if ($null -eq $q) { "?" } else { $q })
    if (($a -eq "available" -or $a -eq "scarce") -and $q -gt 0) { $found += "$type@$zone" }
  }
}
if (-not $found) { "`nNada con stock Y cuota: no se aplica. Cuota 0 = pedir cuota GPU a soporte de Scaleway."; exit 1 }
"`nUtilizables: $($found -join ', ')"
"Aplicar: run.ps1 -Up -Tanda <tanda> -Type <tipo> -Zone <zona>"
