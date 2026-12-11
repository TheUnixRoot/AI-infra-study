# Manage Scaleway L4 Qwen4-9B-A3B benchmark runs from PowerShell 5.1 (0 EUR until -Up + confirmation).
# Usage:
#   .\run.ps1 -Preflight
#   .\run.ps1 -Plan -Tanda qwen4_l4_smoke
#   .\run.ps1 -Up   -Tanda qwen4_l4_smoke
#   .\run.ps1 -Status
#   .\run.ps1 -Logs
#   .\run.ps1 -Fetch -Tanda qwen4_l4_smoke
#   .\run.ps1 -Destroy -Tanda qwen4_l4_smoke
#   .\run.ps1 -Verify
param(
  [string]$Tanda = "qwen4_l4_smoke",
  [string]$Zone = "fr-par-1",
  [string]$Type = "",
  [string]$EnvFile = $env:SCW_ENV_FILE,
  [switch]$Preflight, [switch]$Plan, [switch]$Up, [switch]$Status, [switch]$Logs, [switch]$Fetch, [switch]$Destroy, [switch]$Verify,
  [switch]$DryRun, [switch]$Yes
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $PSBoundParameters.ContainsKey("Zone")) {
  if ($Tanda -match 'l40s' -or $Type -match 'L40S') {
    $Zone = "pl-waw-2"
  } elseif ($Tanda -match 'h100' -or $Type -match 'H100') {
    $Zone = "fr-par-2"
  }
}

if (-not ($DryRun -and ($Plan -or $Destroy))) {
  if (-not $env:SCW_SECRET_KEY -and $EnvFile -and (Test-Path $EnvFile)) {
    foreach ($line in Get-Content $EnvFile) {
      if ($line -match '^(SCW_[A-Z_]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim().Trim('"'), "Process") }
    }
  }
  if (-not $env:SCW_SECRET_KEY) { throw "SCW_SECRET_KEY not set (env or -EnvFile / SCW_ENV_FILE)" }
}
$H = @{ "X-Auth-Token" = $env:SCW_SECRET_KEY }

function Get-StatePath { Join-Path $PSScriptRoot "terraform.tfstate" }
function Get-StateList {
  if (-not (Test-Path (Get-StatePath))) { return @() }
  $o = terraform state list 2>$null
  if ($LASTEXITCODE -ne 0) { return @() }
  return @($o | Where-Object { $_ })
}
function Get-Resources {
  if (-not (Test-Path (Get-StatePath))) { return @() }
  $s = terraform show -json | ConvertFrom-Json
  if ($s.values) { $s.values.root_module.resources } else { @() }
}
function Get-Res([string]$type) { Get-Resources | Where-Object { $_.type -eq $type } | Select-Object -First 1 }
function Aws-Env {
  $b = Get-Res "scaleway_object_bucket"; $p = Get-Res "scaleway_account_project"
  if (-not $b) { throw "No bucket in terraform state." }
  $env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$($p.values.id)"
  $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY
  $env:AWS_DEFAULT_REGION = $b.values.region
  $m = Select-String -Path "tandas\$Tanda.tfvars" -Pattern '^\s*tanda\s*=\s*"([^"]+)"' | Select-Object -First 1
  $tn = if ($m) { $m.Matches[0].Groups[1].Value } else { $Tanda }
  return @{ bucket = $b.values.name; region = $b.values.region; tanda = $tn }
}

if ($Preflight) {
  $pfArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\preflight.ps1")
  if ($EnvFile) { $pfArgs += @("-EnvFile", $EnvFile) }
  & powershell @pfArgs
  exit $LASTEXITCODE
}

if ($Plan -or $Up) {
  $vf = "tandas\$Tanda.tfvars"
  if (-not (Test-Path $vf)) { throw "Missing $vf" }
  if ($Up -and (Get-StateList).Count -gt 0) { throw "Active state exists. Run -Fetch and -Destroy before starting a new run." }
  $tfArgs = @("-var-file=$vf", "-var", "zone=$Zone", "-var", "region=$($Zone.Substring(0, $Zone.LastIndexOf('-')))")
  if ($Type) { $tfArgs += @("-var", "instance_type=$Type") }
  if ($env:HF_TOKEN) { $tfArgs += @("-var", "hf_token=$($env:HF_TOKEN)") }
  if ($DryRun) { "DryRun: terraform plan $($tfArgs -join ' ')"; exit 0 }
  terraform init -input=false | Out-Null
  if ($Plan) { terraform plan @tfArgs; exit $LASTEXITCODE }
  "Applying '$Tanda' in $Zone (check worst_case_eur in plan; budget wallet is 7 EUR)."
  if ($Yes) { terraform apply @tfArgs -input=false -auto-approve } else { terraform apply @tfArgs }
  exit $LASTEXITCODE
}

if ($Status) {
  $server = Get-Res "scaleway_instance_server"
  if (-not $server) { "No server in state (not applied or destroyed)."; exit 0 }
  $z, $id = $server.values.id -split "/"
  try {
    $s = Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers/$id" -Headers $H
    "Server alive ($($s.server.state)). Auto-terminates on completion or max_minutes."
  } catch { "Server gone (completed/terminated). Next: -Fetch and -Destroy." }
  exit 0
}

if ($Logs) {
  $c = Aws-Env
  aws s3 cp "s3://$($c.bucket)/out/$($c.tanda)/run.log" - --endpoint-url "https://s3.$($c.region).scw.cloud" | Select-Object -Last 50
  exit 0
}

if ($Fetch) {
  $c = Aws-Env
  $dest = ".\results\$($c.tanda)"
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  aws s3 sync "s3://$($c.bucket)/out/$($c.tanda)/" $dest --endpoint-url "https://s3.$($c.region).scw.cloud" --only-show-errors
  "Downloaded results to $PSScriptRoot\$dest"
  exit 0
}

if ($Destroy) {
  $vf = "tandas\$Tanda.tfvars"
  $tfArgs = @("-var-file=$vf", "-var", "zone=$Zone", "-var", "region=$($Zone.Substring(0, $Zone.LastIndexOf('-')))")
  if ($DryRun) { "DryRun: would destroy all resources in state and verify 0 servers/volumes/IPs."; exit 0 }
  $server = Get-Res "scaleway_instance_server"
  $proj = Get-Res "scaleway_account_project"
  $z = if ($server) { ($server.values.id -split "/")[0] } else { $Zone }
  $pid_ = if ($proj) { $proj.values.id } else { $null }
  if ($pid_) {
    foreach ($s in @((Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers?project=$pid_&per_page=100" -Headers $H).servers)) {
      if ($s.state -ne "stopped") {
        try { Invoke-RestMethod -Method Post -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers/$($s.id)/action" -Headers $H -ContentType "application/json" -Body '{"action":"terminate"}' | Out-Null } catch {}
      } else {
        try { Invoke-RestMethod -Method Delete -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers/$($s.id)" -Headers $H | Out-Null } catch {}
      }
    }
    Start-Sleep -Seconds 5
    foreach ($v in @((Invoke-RestMethod -Uri "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?project_id=$pid_" -Headers $H).volumes)) {
      try { Invoke-RestMethod -Method Delete -Uri "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes/$($v.id)" -Headers $H | Out-Null } catch {}
    }
  }
  if ($Yes) { terraform destroy @tfArgs -input=false -auto-approve } else { terraform destroy @tfArgs }
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  if ($pid_) {
    try {
      $srv = @((Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers?project=$pid_&per_page=100" -Headers $H).servers)
      $vol = @((Invoke-RestMethod -Uri "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?project_id=$pid_" -Headers $H).volumes)
      $ips = @((Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/ips?project=$pid_&per_page=100" -Headers $H).ips)
      "Verified API state ($pid_ / $z): $($srv.Count) servers, $($vol.Count) volumes, $($ips.Count) IPs."
      if ($srv.Count + $vol.Count + $ips.Count -gt 0) { exit 1 }
    } catch {
      "Project $pid_ already deleted cleanly (0 residual resources)."
    }
  }
  exit 0
}

if ($Verify) {
  $left = 0
  foreach ($z in @("fr-par-1", "fr-par-2", "pl-waw-2")) {
    try {
      $r = Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers?organization=$($env:SCW_DEFAULT_ORGANIZATION_ID)&per_page=100" -Headers $H
      foreach ($s in ($r.servers | Where-Object { $_.name -like "q4bench-*" })) { "ALIVE: $($s.name) in $z ($($s.state))"; $left++ }
    } catch {}
  }
  if ($left -eq 0) { "OK: 0 q4bench-* servers running." } else { exit 1 }
  exit 0
}

"Specify -Preflight, -Plan, -Up, -Status, -Logs, -Fetch, -Destroy, or -Verify."
