# Una tanda de entrenamiento en Scaleway, de principio a fin, desde TU terminal (los agentes no manejan las claves):
#
#   run.ps1 -Preflight                                    # stock + cuota, no gasta
#   run.ps1 -Plan -Tanda tanda0_probe -Type L4-1-24G      # terraform plan, no gasta
#   run.ps1 -Up   -Tanda tanda0_probe -Type L4-1-24G      # terraform apply (pide "yes"; muestra el peor caso en EUR)
#   run.ps1 -Status                                       # sigue el servidor? (desaparecido = termino)
#   run.ps1 -Logs                                         # cola del log subido al bucket
#   run.ps1 -Fetch                                        # baja out/<tanda>/ a results\<tanda>\
#   run.ps1 -Destroy                                      # proyecto, bucket, claves y volumenes huerfanos: 0 EUR/h
#   run.ps1 -Verify                                       # comprueba que no quedan servidores train-*
#
# Reglas: una sola tanda viva a la vez (-Up se niega si el state no esta vacio), nunca -auto-approve, y SIEMPRE
# -Fetch -> -Destroy antes de la siguiente tanda. Credenciales del entorno (SCW_ACCESS_KEY, SCW_SECRET_KEY,
# SCW_DEFAULT_ORGANIZATION_ID) o de -EnvFile / $env:SCW_ENV_FILE (solo lineas SCW_*; nunca se imprimen).
param(
  [string]$Tanda = "tanda0_probe",
  [string]$Zone = "",
  [string]$Type = "",
  [string]$EnvFile = $env:SCW_ENV_FILE,
  [switch]$Preflight, [switch]$Plan, [switch]$Up, [switch]$Status, [switch]$Logs, [switch]$Fetch, [switch]$Destroy, [switch]$Verify
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $env:SCW_SECRET_KEY -and $EnvFile -and (Test-Path $EnvFile)) {
  foreach ($line in Get-Content $EnvFile) {
    if ($line -match '^(SCW_[A-Z_]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim().Trim('"'), "Process") }
  }
}
if (-not $env:SCW_SECRET_KEY) { throw "SCW_SECRET_KEY no definida (entorno o -EnvFile / SCW_ENV_FILE)" }
$H = @{ "X-Auth-Token" = $env:SCW_SECRET_KEY }

function Get-Resources { $s = terraform show -json | ConvertFrom-Json; if ($s.values) { $s.values.root_module.resources } else { @() } }
function Get-Res([string]$type) { Get-Resources | Where-Object { $_.type -eq $type } | Select-Object -First 1 }
function Aws-Env {
  $b = Get-Res "scaleway_object_bucket"; $p = Get-Res "scaleway_account_project"
  if (-not $b) { throw "No hay bucket en el state: nada aplicado (o ya destruido)." }
  # El bucket vive en el proyecto de la tanda: el endpoint S3 lo busca como "<access key>@<project id>".
  $env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$($p.values.id)"
  $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY
  $env:AWS_DEFAULT_REGION = $b.values.region
  # Nombre de la tanda = variable `tanda` del tfvars (la misma que usa el bucket y out/<tanda>/).
  $m = Select-String -Path "tandas\$Tanda.tfvars" -Pattern '^\s*tanda\s*=\s*"([^"]+)"' | Select-Object -First 1
  $name = if ($m) { $m.Matches[0].Groups[1].Value } else { "tanda0" }
  return @{ bucket = $b.values.name; region = $b.values.region; tanda = $name }
}

if ($Preflight) { & powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\preflight.ps1" -EnvFile $EnvFile; exit $LASTEXITCODE }

if ($Plan -or $Up) {
  $vf = "tandas\$Tanda.tfvars"
  if (-not (Test-Path $vf)) { throw "No existe $vf (disponibles: $((Get-ChildItem tandas -Filter *.tfvars).BaseName -join ', '))" }
  if ($Up -and (terraform state list 2>$null)) { throw "Hay recursos vivos en el state: haz -Fetch y -Destroy de la tanda anterior antes de -Up." }
  $z = if ($Zone) { $Zone } else { "fr-par-2" }
  $tfArgs = @("-var-file=$vf", "-var", "zone=$z", "-var", "region=$($z.Substring(0, $z.LastIndexOf('-')))")
  if ($Type) { $tfArgs += @("-var", "instance_type=$Type") }
  terraform init -input=false | Out-Null
  if ($Plan) { terraform plan @tfArgs; exit $LASTEXITCODE }
  "`nTanda '$Tanda' en $z. El peor caso en EUR lo valida terraform (precondicion max_eur) y se muestra en el plan."
  terraform apply @tfArgs
  if ($LASTEXITCODE -eq 0) { "`nLanzada. Sigue con -Status / -Logs; al terminar: -Fetch y -Destroy (obligatorio)." }
  exit $LASTEXITCODE
}

if ($Status) {
  $server = Get-Res "scaleway_instance_server"
  if (-not $server) { "Sin servidor en el state: nada aplicado (o destruido)."; exit 0 }
  $zone, $id = $server.values.id -split "/"
  try {
    $s = Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$zone/servers/$id" -Headers $H
    "Servidor vivo ($($s.server.state)): la tanda sigue. Se borra solo al terminar o al tope de max_minutes."
  } catch { "Servidor desaparecido: la tanda termino. Siguiente: -Fetch y luego -Destroy." }
  exit 0
}

if ($Logs) {
  $c = Aws-Env
  aws s3 cp "s3://$($c.bucket)/out/$($c.tanda)/run.log" - --endpoint-url "https://s3.$($c.region).scw.cloud" | Select-Object -Last 40
  exit 0
}

if ($Fetch) {
  $c = Aws-Env
  $dest = ".\results\$($c.tanda)"
  aws s3 sync "s3://$($c.bucket)/out/$($c.tanda)/" $dest --endpoint-url "https://s3.$($c.region).scw.cloud"
  "Resultados en $PSScriptRoot\$dest (ignorado por git). exit_code del entrenamiento: $(if (Test-Path "$dest\exit_code.txt") { (Get-Content "$dest\exit_code.txt").Trim() } else { 'no escrito (tope duro o fallo)' })"
  "Siguiente: -Destroy"
  exit 0
}

if ($Destroy) {
  $server = Get-Res "scaleway_instance_server"
  $z = if ($Zone) { $Zone } elseif ($server) { ($server.values.id -split "/")[0] } else { "fr-par-2" }
  $pid_ = (Get-Res "scaleway_account_project").values.id
  if ($pid_) {
    # El servidor se borra solo pero deja su volumen raiz: bloquea el borrado del proyecto y sigue facturando. Fuera.
    $vols = (Invoke-RestMethod -Uri "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?project_id=$pid_" -Headers $H).volumes
    foreach ($v in $vols) {
      "Borrando volumen huerfano $($v.name)"
      Invoke-RestMethod -Method Delete -Uri "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes/$($v.id)" -Headers $H | Out-Null
    }
  }
  terraform destroy -var-file="tandas\$Tanda.tfvars" -var "zone=$z" -var "region=$($z.Substring(0, $z.LastIndexOf('-')))"
  if ($LASTEXITCODE -eq 0) { "`nDestruido. Comprobando que no quedan servidores..."; & $PSCommandPath -Verify -Zone $z }
  exit $LASTEXITCODE
}

if ($Verify) {
  $zones = if ($Zone) { @($Zone) } else { @("fr-par-1", "fr-par-2", "pl-waw-2") }
  $left = 0
  foreach ($z in $zones) {
    try {
      $r = Invoke-RestMethod -Uri "https://api.scaleway.com/instance/v1/zones/$z/servers?organization=$($env:SCW_DEFAULT_ORGANIZATION_ID)&per_page=100" -Headers $H
      foreach ($s in ($r.servers | Where-Object { $_.name -like "train-*" })) { "QUEDA servidor $($s.name) en $z ($($s.state))"; $left++ }
    } catch { "No pude consultar $z : $($_.Exception.Message)" }
  }
  if ($left -eq 0) { "OK: ningun servidor train-* vivo." } else { "ATENCION: hay servidores facturando. Borralos en la consola o con -Destroy."; exit 1 }
  exit 0
}

"Nada que hacer: indica -Preflight, -Plan, -Up, -Status, -Logs, -Fetch, -Destroy o -Verify."
