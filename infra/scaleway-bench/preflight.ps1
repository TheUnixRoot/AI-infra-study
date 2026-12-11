# Free Scaleway stock & GPU quota check (0 EUR).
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
if (-not $env:SCW_SECRET_KEY) { throw "SCW_SECRET_KEY not set (env or -EnvFile / SCW_ENV_FILE)" }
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
    "{0,-12} {1,-10} {2,-12} quota {3}" -f $type, $zone, $a, $(if ($null -eq $q) { "?" } else { $q })
    if (($a -eq "available" -or $a -eq "scarce") -and $q -gt 0) { $found += "$type@$zone" }
  }
}
if (-not $found) { "`nNo usable SKU with stock AND quota."; exit 1 }
"`nUsable: $($found -join ', ')"
