# Una tanda de entrenamiento en Scaleway, de principio a fin, desde TU terminal (los agentes no manejan las claves):
#
#   run.ps1 -Preflight                                    # stock + cuota, no gasta
#   run.ps1 -Plan -Tanda tanda0_probe -Type L4-1-24G      # terraform plan, no gasta
#   run.ps1 -Stage -DryRun -Tanda tanda1_heal             # SIN credenciales ni red: comprueba entradas y muestra el plan de subida
#   run.ps1 -Stage -Tanda tanda1_heal [-Yes]              # crea SOLO proyecto + bucket y sube el modelo y el corpus (NO enciende GPU); -Yes = sin 'yes' interactivo (tambien en -Up y -Destroy: solo tras tu OK explicito)
#   run.ps1 -Up   -Tanda tanda0_probe -Type L4-1-24G      # terraform apply (pide "yes"; muestra el peor caso en EUR)
#   run.ps1 -Status                                       # sigue el servidor? (desaparecido = termino)
#   run.ps1 -Logs                                         # cola del log subido al bucket
#   run.ps1 -Fetch [-All]                                 # baja out/<tanda>/ a results\<tanda>\ + SOLO el estado entrenable exportado (~1,4 GB); -All = todo
#   run.ps1 -Destroy [-KeepBucket|-PurgeBucket [-Force]] [-DryRun]
#                                                         # SIEMPRE: instancia, volumenes, IP, IAM y bundle fuera + verificado por API (0 servidores, 0 volumenes, 0 IPs).
#                                                         # BUCKET + proyecto: solo se borran si el entrenamiento termino bien (final.json descargado con
#                                                         # -Fetch, rule success|completed, exit_code 0, estado exportado en local); si algo fallo o aborto se CONSERVAN
#                                                         # (input/ intacto: reintentar -Up sin repetir los ~41 min de subida). -KeepBucket los conserva siempre;
#                                                         # -PurgeBucket los borra siempre (sin estado entrenado sin descargar, salvo -Force)
#   run.ps1 -ClearOut                                     # vacia out/<tanda>/ del bucket (tras -Fetch) antes de reintentar -Up; no toca input/. SE NIEGA si hay un estado de entrenamiento
#                                                         # (state_*.ptstate) en el bucket: promuevelo antes con -PromoteState, o usa -Force si quieres perderlo.
#   run.ps1 -PromoteState                                 # copia (en el bucket, sin bajarlo) el state_*_step<N>.ptstate de out/<tanda>/ a input/resume/resume.pt para CONTINUAR en otra tanda (USE_RESUME=1)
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
  [switch]$Preflight, [switch]$Plan, [switch]$Up, [switch]$Status, [switch]$Logs, [switch]$Fetch, [switch]$Destroy, [switch]$Verify,
  [switch]$Stage, [switch]$DryRun, [switch]$Yes, [switch]$All, [switch]$Force, [switch]$KeepBucket, [switch]$PurgeBucket, [switch]$ClearOut, [switch]$PromoteState,
  [string]$ModelDir = "..\..\b3_4_qwen4_9b_surgery\out\Qwen4-9B-v2-BF16",
  [string]$DataDir = "..\..\b3_4_qwen4_9b_surgery\data_heal",
  [double]$UpMbps = 0,
  # Trabajo que se stagea/descarga: heal = healing Qwen4 (por defecto, comportamiento historico) | klqat = KL-QAT N3A-1 de Qwen3.5-2B (b3_1).
  [ValidateSet("heal", "klqat")][string]$Job = "heal"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($Job -eq "klqat") {
  # Mismas reglas de bucket/computo, otras entradas y otro nombre de salida: out/<tanda>/klqat/{final.json,pack_*.safetensors,...}
  $OutSub = "klqat"; $StatePattern = "pack_*.safetensors"; $StateRegex = 'pack_.*\.safetensors'
  # FAMILIA de modelo (perfil en families\<familia>.json): comentario `# model_family = gemma4` del tfvars (defecto qwen35 = comportamiento historico).
  # El perfil dice DONDE estan el modelo y el corpus, QUE ficheros y comprobaciones exige -Stage, y QUE bundle/preflight/runner usa la familia.
  # Tamano del modelo: comentario `# model_size = 4b` del tfvars (defecto del perfil: 2b en qwen35, e2b en gemma4); sustituye {size} en model_stage_dir.
  $Family = "qwen35"
  $tf = "tandas\$Tanda.tfvars"
  if (Test-Path $tf) { $mf = Select-String -Path $tf -Pattern '^\s*#\s*model_family\s*=\s*([a-z0-9_]+)' | Select-Object -First 1; if ($mf) { $Family = $mf.Matches[0].Groups[1].Value } }
  $ProfilePath = "families\$Family.json"
  if (-not (Test-Path $ProfilePath)) { throw "Familia '$Family' sin perfil ($ProfilePath). Disponibles: $((Get-ChildItem families -Filter *.json).BaseName -join ', ')" }
  $Prof = Get-Content $ProfilePath -Raw | ConvertFrom-Json
  # Workspace de terraform de la familia (state propio). Sin campo = `default` (el del 4B/2B, comportamiento historico). SIEMPRE via TF_WORKSPACE, para TODAS las ordenes.
  $env:TF_WORKSPACE = $(if ($Prof.terraform_workspace) { [string]$Prof.terraform_workspace } else { "default" })
  $msz = $Prof.default_size
  if (Test-Path $tf) { $mm = Select-String -Path $tf -Pattern '^\s*#\s*model_size\s*=\s*([a-z0-9]+)' | Select-Object -First 1; if ($mm) { $msz = $mm.Matches[0].Groups[1].Value } }
  # Las rutas del perfil llevan '/' (JSON sin escapes); Resolve-Path las acepta tal cual en Windows, pero se normalizan a '\' para los mensajes.
  if (-not $PSBoundParameters.ContainsKey("ModelDir")) { $ModelDir = ($Prof.model_stage_dir -replace '\{size\}', $msz).Replace('/', [string][char]92) }
  if (-not $PSBoundParameters.ContainsKey("DataDir")) { $DataDir = $Prof.data_dir.Replace('/', [string][char]92) }
} else {
  $OutSub = "heal"; $StatePattern = "heal_state_*.safetensors"; $StateRegex = 'heal_state_.*\.safetensors'
}
# Fichero exportado que descarga -Fetch y que exige -Destroy (final.json "export"): heal = nombre de fichero; klqat = 'best'|'last' -> pack_<x>.safetensors.
function Get-ExportFile($f) {
  if (-not $f.export) { return $null }
  if ($Job -eq "klqat") { return "pack_$($f.export).safetensors" }
  return [string]$f.export
}
# Regla del bucket: una tanda sonda (tanda0) conserva SIEMPRE input/ (proyecto + bucket) aunque termine bien, para no repetir la subida antes de la tanda 1.
# Se declara en el tfvars con una linea de comentario `# keep_bucket = true` (no es una variable de terraform).
function Test-KeepBucketDeclared {
  $vf = "tandas\$Tanda.tfvars"
  return [bool](Test-Path $vf) -and [bool](Select-String -Path $vf -Pattern '^\s*#\s*keep_bucket\s*=\s*true' -Quiet)
}
$BillingNote = "VERIFICA EN LA CONSOLA DE SCALEWAY, antes del primer -Up: (1) tarifa vigente del SKU, (2) que la facturacion es por minuto (b3_5 cobro 1,27 EUR por ~27 min de H100: coherente, no probado) y (3) cuota/stock (-Preflight)."
if (-not ($DryRun -and ($Stage -or $Destroy)) -and -not $env:HEAL_TEST_DIR) {
  if (-not $env:SCW_SECRET_KEY -and $EnvFile -and (Test-Path $EnvFile)) {
    foreach ($line in Get-Content $EnvFile) {
      if ($line -match '^(SCW_[A-Z_]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim().Trim('"'), "Process") }
    }
  }
  if (-not $env:SCW_SECRET_KEY) { throw "SCW_SECRET_KEY no definida (entorno o -EnvFile / SCW_ENV_FILE)" }
}
$H = @{ "X-Auth-Token" = $env:SCW_SECRET_KEY }
# Recursos que puede haber en el state tras un -Stage (sin GPU): cualquier otro (instancia, IAM, objetos del bundle) = tanda viva.
$StageOnlyResources = '^(random_id\.suffix|scaleway_account_project\.train|scaleway_object_bucket\.train)$'
# --- Costuras de PRUEBA (solo si HEAL_TEST_DIR esta definida; las usa tests/test_heal_n1.py): sin red, sin terraform real, sin credenciales.
$TestDir = $env:HEAL_TEST_DIR
if ($TestDir) { "[MODO PRUEBA] HEAL_TEST_DIR=${TestDir}: no se llama a Scaleway ni a terraform destroy." }
function Write-TestLog([string]$m) { Add-Content -Path (Join-Path $TestDir "calls.log") -Value $m }
function Invoke-Scw([string]$Method, [string]$Uri) {
  if ($TestDir) {
    Write-TestLog "$Method $Uri"
    if ($Method -eq "Delete") { $id = ($Uri -split "/")[-1]; Set-Content -Path (Join-Path $TestDir "deleted_$id") -Value "1"; return $null }
    $f = Join-Path $TestDir ((($Uri -replace '^https://api\.scaleway\.com/', '') -replace '[/?=&]', '_') + ".json")
    $o = if (Test-Path $f) { Get-Content $f -Raw | ConvertFrom-Json } else { [pscustomobject]@{ servers = @(); volumes = @(); ips = @() } }
    if ($o.volumes) { $o.volumes = @($o.volumes | Where-Object { -not (Test-Path (Join-Path $TestDir "deleted_$($_.id)")) }) }
    return $o
  }
  if ($Method -eq "Delete") { Invoke-RestMethod -Method Delete -Uri $Uri -Headers $H | Out-Null; return $null }
  return Invoke-RestMethod -Uri $Uri -Headers $H
}
function Invoke-Tf([string[]]$TfArgs) {
  if ($TestDir) { Write-TestLog ("terraform " + ($TfArgs -join " ")); $global:LASTEXITCODE = 0; return }
  & terraform @TfArgs
}
function Get-StateList {
  if ($TestDir) { $f = Join-Path $TestDir "state.txt"; if (Test-Path $f) { return @(Get-Content $f | Where-Object { $_ }) } else { return @() } }
  # Sin state (nada aplicado) `terraform state list` escribe un error en stderr: con $ErrorActionPreference = "Stop" eso aborta en PS 5.1.
  if (-not (Test-Path (Get-StatePath))) { return @() }
  $o = terraform state list 2>$null
  if ($LASTEXITCODE -ne 0) { return @() }
  return @($o | Where-Object { $_ })
}

function Get-Resources { $s = terraform show -json | ConvertFrom-Json; if ($s.values) { $s.values.root_module.resources } else { @() } }
function Get-Res([string]$type) { Get-Resources | Where-Object { $_.type -eq $type } | Select-Object -First 1 }
function Get-TandaName {
  $m = Select-String -Path "tandas\$Tanda.tfvars" -Pattern '^\s*tanda\s*=\s*"([^"]+)"' | Select-Object -First 1
  return $(if ($m) { $m.Matches[0].Groups[1].Value } else { "tanda0" })
}
function Aws-Env {
  if ($TestDir) { return @{ bucket = "bkt-test"; region = "fr-par"; tanda = (Get-TandaName) } }
  $b = Get-Res "scaleway_object_bucket"; $p = Get-Res "scaleway_account_project"
  if (-not $b) { throw "No hay bucket en el state: nada aplicado (o ya destruido)." }
  # El bucket vive en el proyecto de la tanda: el endpoint S3 lo busca como "<access key>@<project id>".
  $env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$($p.values.id)"
  $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY
  $env:AWS_DEFAULT_REGION = $b.values.region
  # Nombre de la tanda = variable `tanda` del tfvars (la misma que usa el bucket y out/<tanda>/).
  $name = Get-TandaName
  return @{ bucket = $b.values.name; region = $b.values.region; tanda = $name }
}

# STATE y WORKSPACE. Cada familia puede tener su propio workspace de terraform (perfil families\<familia>.json, campo terraform_workspace): state separado, mismos .tf. Asi el
# bucket del 4B (workspace `default`) y el de Gemma (`klqatgemma4`) conviven sin pisarse. Se fija SIEMPRE por la variable TF_WORKSPACE (nunca `workspace select`, que persiste
# en .terraform/environment y desviaria las siguientes ordenes de otra familia).
function Get-StatePath {
  $ws = $env:TF_WORKSPACE
  if ($ws -and $ws -ne "default") { return (Join-Path (Join-Path (Join-Path $PSScriptRoot "terraform.tfstate.d") $ws) "terraform.tfstate") }
  return (Join-Path $PSScriptRoot "terraform.tfstate")
}
# GUARDA: dentro de UN state, `tanda` da nombre al proyecto y al bucket (aiinfra-<tanda>-<hex>); aplicar otra tanda con un bucket vivo en ese state lo REEMPLAZA (se borra el
# bucket y su input/). Se niega a -Stage/-Plan/-Up si el bucket del state es de otra tanda: -Destroy primero. Lee el JSON del state directamente (sin llamar a terraform: rapido).
function Assert-SameTandaInState([switch]$WarnOnly) {
  if ($TestDir) { return }
  $sp = Get-StatePath
  if (-not (Test-Path $sp)) { return }
  $st = Get-Content $sp -Raw | ConvertFrom-Json
  $b = @($st.resources | Where-Object { $_.type -eq "scaleway_object_bucket" }) | Select-Object -First 1
  if (-not $b) { return }
  $name = [string]$b.instances[0].attributes.name
  $cur = Get-TandaName
  if ($name -notmatch ("^aiinfra-" + [regex]::Escape($cur) + "-[0-9a-f]+$")) {
    if ($WarnOnly) { "AVISO: el state de terraform (workspace '$(if ($env:TF_WORKSPACE) { $env:TF_WORKSPACE } else { 'default' })') tiene el bucket '$name' (otra tanda que '$cur'): un -Stage/-Up real de '$cur' se NEGARIA hasta destruir esa tanda."; return }
    throw "El state de terraform tiene el bucket '$name', de OTRA tanda que '$cur'. Aplicar '$cur' lo REEMPLAZARIA (borraria su input/). Haz -Destroy -KeepBucket/-PurgeBucket de la tanda viva primero, o usa un workspace propio (campo terraform_workspace del perfil de familia)."
  }
}

if ($Preflight) {
  # -EnvFile solo si hay valor: un argumento vacio hace que el powershell hijo falle con "Falta un argumento para el parametro 'EnvFile'".
  $pfArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$PSScriptRoot\preflight.ps1")
  if ($EnvFile) { $pfArgs += @("-EnvFile", $EnvFile) }
  & powershell @pfArgs
  exit $LASTEXITCODE
}

if ($Stage) {
  # Sube el modelo (v2, 16,8 GiB) y el corpus al bucket ANTES de encender ninguna GPU. Crea solo proyecto + bucket (terraform -target):
  # no hay instancia, ni IAM, ni bundle, asi que no hay GPU facturando. El bucket y su contenido tienen coste de almacenamiento
  # (orden de centimos al mes; verifica la tarifa) hasta el -Destroy, que lo borra todo (force_destroy).
  $vf = "tandas\$Tanda.tfvars"
  Assert-SameTandaInState -WarnOnly:$DryRun
  if (-not (Test-Path $vf)) { throw "No existe $vf (disponibles: $((Get-ChildItem tandas -Filter *.tfvars).BaseName -join ', '))" }
  $model = (Resolve-Path -LiteralPath $ModelDir).Path
  $data = (Resolve-Path -LiteralPath $DataDir).Path
  $leaf = Split-Path $model -Leaf
  # --- comprobaciones locales (sin red ni credenciales)
  if ($Job -eq "klqat") {
    # KL-QAT (familia del perfil): ficheros y comprobaciones de paso/fallo definidos en families\$Family.json.
    foreach ($f in $Prof.model_files) {
      if (-not (Test-Path (Join-Path $model $f))) { throw "Falta $f en $model ($($Prof.model_pass.hint))" }
    }
    $mp = Get-Content (Join-Path $model $Prof.model_pass.file) -Raw | ConvertFrom-Json
    if (-not ($mp.($Prof.model_pass.field) -eq $Prof.model_pass.equals)) { throw "$($Prof.model_pass.file): '$($Prof.model_pass.field)' != $($Prof.model_pass.equals): el modelo no esta verificado (familia $Family), no se sube. $($Prof.model_pass.hint)" }
    foreach ($f in $Prof.data_files) {
      if (-not (Test-Path (Join-Path $data $f))) { throw "Falta $f en $data ($($Prof.data_pass.hint))" }
    }
    $dv = Get-Content (Join-Path $data $Prof.data_pass.file) -Raw | ConvertFrom-Json
    if (-not ($dv.($Prof.data_pass.field) -eq $Prof.data_pass.equals)) { throw "El corpus no esta verificado ($($Prof.data_pass.file): '$($Prof.data_pass.field)' != $($Prof.data_pass.equals), familia $Family): no se sube. $($Prof.data_pass.hint)" }
  } else {
    $idxPath = Join-Path $model "model.safetensors.index.json"
    if (-not (Test-Path $idxPath)) { throw "$model no parece un checkpoint HF (falta model.safetensors.index.json)" }
    if (-not (Test-Path (Join-Path $model "v2_provenance.json"))) { throw "Falta v2_provenance.json: -Stage solo sube Qwen4-9B-v2-BF16 (la semilla del healing), no v1 ni otro directorio." }
    $shards = @((Get-Content $idxPath -Raw | ConvertFrom-Json).weight_map.PSObject.Properties.Value | Sort-Object -Unique)
    foreach ($s in $shards) { if (-not (Test-Path (Join-Path $model $s))) { throw "Falta el shard $s" } }
    if (-not (Test-Path (Join-Path $model "config.json"))) { throw "Falta config.json en $model" }
    foreach ($f in "train_ids.npy", "heldout_ids.npy", "heldout_meta.json", "reference.json", "train_meta.json") {
      if (-not (Test-Path (Join-Path $data $f))) { throw "Falta $f en $data (python b3_4_qwen4_9b_surgery\scripts\heal_n1_data.py)" }
    }
    $tm = Get-Content (Join-Path $data "train_meta.json") -Raw | ConvertFrom-Json
    if (-not ($tm.verification -and $tm.verification.pass -eq $true)) { throw "El corpus no esta verificado (python scripts\heal_n1_data.py --verify): no se sube." }
  }
  $mfiles = @(Get-ChildItem $model -File -Recurse); $dfiles = @(Get-ChildItem $data -File -Recurse)
  $bytes = ($mfiles | Measure-Object Length -Sum).Sum + ($dfiles | Measure-Object Length -Sum).Sum
  "`nStage de la tanda '$Tanda'"
  "  modelo : $model  ($($mfiles.Count) ficheros, $([math]::Round(($mfiles | Measure-Object Length -Sum).Sum / 1GB, 2)) GiB) -> s3://<bucket>/input/model/$leaf/"
  "  corpus : $data  ($($dfiles.Count) ficheros, $([math]::Round(($dfiles | Measure-Object Length -Sum).Sum / 1MB, 1)) MiB, verificado) -> s3://<bucket>/input/data/"
  $rates = if ($UpMbps -gt 0) { @($UpMbps) } else { @(20, 50, 100) }
  "  subida estimada ($([math]::Round($bytes / 1GB, 2)) GiB): " + (($rates | ForEach-Object { "$_ Mbps = $([math]::Round($bytes * 8 / ($_ * 1e6) / 60)) min" }) -join " | ") + "   (tu ancho de banda de subida NO esta medido)"
  "  coste: 0 EUR de GPU; almacenamiento del bucket hasta -Destroy. $BillingNote"
  if ($DryRun) {
    "`n[DryRun] no se ha hecho nada. Con credenciales, -Stage ejecutaria:"
    "  terraform init -input=false"
    "  terraform apply -target=random_id.suffix -target=scaleway_account_project.train -target=scaleway_object_bucket.train -var-file=$vf ...   (pide 'yes')"
    "  aws s3 sync `"$model`" s3://<bucket>/input/model/$leaf/ --endpoint-url https://s3.<region>.scw.cloud"
    "  aws s3 sync `"$data`" s3://<bucket>/input/data/ --endpoint-url https://s3.<region>.scw.cloud"
    "  y comprobaria ficheros y tamanos en el bucket contra los locales."
    exit 0
  }
  if (-not (Get-Command aws -ErrorAction SilentlyContinue)) { throw "Falta la CLI 'aws' en el PATH (la usa -Stage para subir en multiparte)." }
  if (Get-StateList | Where-Object { $_ -notmatch $StageOnlyResources }) { throw "Hay una tanda viva en el state: -Fetch y -Destroy antes de -Stage." }
  $z = if ($Zone) { $Zone } else { "fr-par-2" }
  $tfArgs = @("-var-file=$vf", "-var", "zone=$z", "-var", "region=$($z.Substring(0, $z.LastIndexOf('-')))")
  terraform init -input=false | Out-Null
  "`n$BillingNote`n`nCreando SOLO proyecto + bucket (no se crea ninguna instancia, IAM ni bundle)."
  $tgt = @("-target=random_id.suffix", "-target=scaleway_account_project.train", "-target=scaleway_object_bucket.train")
  # Muestra SIEMPRE lo que se va a crear. `-Yes` (solo para -Stage, que no crea computo) aplica sin pedir 'yes'; sin -Yes terraform lo pide.
  terraform plan @tgt @tfArgs -input=false -no-color 2>&1 | Select-String -Pattern '^\s*(# scaleway|# random|Plan:)' | ForEach-Object { $_.Line.TrimEnd() }
  if ($Yes) { terraform apply @tgt @tfArgs -input=false -auto-approve } else { terraform apply @tgt @tfArgs }
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  $c = Aws-Env
  $ep = "https://s3.$($c.region).scw.cloud"
  $mbytes = ($mfiles | Measure-Object Length -Sum).Sum; $dbytes = ($dfiles | Measure-Object Length -Sum).Sum
  # Scaleway limita a 1000 PARTES por subida multiparte. Con los 8 MiB por defecto de aws, un fichero de mas de ~7,8 GiB falla al llegar a la parte 1001
  # (Tanda 0 del 4B, 2026-12-08: se perdio una hora de subida). Trozos de 64 MiB = hasta ~62 GiB por fichero; config propia (no se toca ~/.aws/config).
  $awsCfg = Join-Path ([System.IO.Path]::GetTempPath()) "aws_config_scw_multipart"
  Set-Content -Path $awsCfg -Value "[default]`ns3 =`n  multipart_chunksize = 64MB`n  multipart_threshold = 64MB`n  max_concurrent_requests = 10" -Encoding ASCII
  $env:AWS_CONFIG_FILE = $awsCfg
  $big = @(($mfiles + $dfiles) | Where-Object { $_.Length -gt 1000 * 64MB })
  if ($big.Count) { throw "Fichero de mas de 62 GiB ($($big[0].Name)): sube el multipart_chunksize (Scaleway admite 1000 partes como maximo)." }
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  "`nSubiendo modelo -> s3://$($c.bucket)/input/model/$leaf/ (reanudable: repetir -Stage no vuelve a subir lo ya completo)"
  aws s3 sync $model "s3://$($c.bucket)/input/model/$leaf/" --endpoint-url $ep --only-show-errors
  if ($LASTEXITCODE -ne 0) { throw "Fallo la subida del modelo (repite -Stage para reanudar)." }
  $tModel = $sw.Elapsed.TotalSeconds
  "Modelo subido: $([math]::Round($mbytes / 1GB, 2)) GiB en $([math]::Round($tModel / 60, 1)) min = $([math]::Round($mbytes * 8 / 1e6 / [math]::Max($tModel, 1), 1)) Mbps medios (incluye lo que ya estuviera subido si se reanuda)"
  "`nSubiendo corpus -> s3://$($c.bucket)/input/data/"
  aws s3 sync $data "s3://$($c.bucket)/input/data/" --endpoint-url $ep --only-show-errors
  if ($LASTEXITCODE -ne 0) { throw "Fallo la subida del corpus." }
  "Subida total: $([math]::Round($bytes / 1GB, 2)) GiB en $([math]::Round($sw.Elapsed.TotalMinutes, 1)) min = $([math]::Round($bytes * 8 / 1e6 / [math]::Max($sw.Elapsed.TotalSeconds, 1), 1)) Mbps medios"
  # verificacion: cada fichero local esta en el bucket con el mismo tamano
  $remote = @{}
  foreach ($ln in (aws s3 ls "s3://$($c.bucket)/input/" --recursive --endpoint-url $ep)) {
    if ($ln -match '^\S+\s+\S+\s+(\d+)\s+(.+)$') { $remote[$Matches[2].Trim()] = [int64]$Matches[1] }
  }
  $bad = 0
  foreach ($set in @(@{ root = $model; prefix = "input/model/$leaf/"; files = $mfiles }, @{ root = $data; prefix = "input/data/"; files = $dfiles })) {
    foreach ($f in $set.files) {
      $rel = $f.FullName.Substring($set.root.Length).TrimStart('\', '/').Replace('\', '/')
      $key = $set.prefix + $rel
      if (-not $remote.ContainsKey($key) -or $remote[$key] -ne $f.Length) { "FALTA o tamano distinto: $key"; $bad++ }
    }
  }
  if ($bad) { throw "$bad ficheros no coinciden en el bucket: repite -Stage." }
  "`nOK: $($mfiles.Count + $dfiles.Count) ficheros verificados en s3://$($c.bucket)/input/ . Sigue sin haber GPU. Siguiente: -Plan y, con tu OK explicito, -Up. Si desistes: -Destroy -Force (borra bucket y contenido; -Force porque no hay nada entrenado que bajar)."
  exit 0
}

if ($Plan -or $Up) {
  $vf = "tandas\$Tanda.tfvars"
  Assert-SameTandaInState
  if (-not (Test-Path $vf)) { throw "No existe $vf (disponibles: $((Get-ChildItem tandas -Filter *.tfvars).BaseName -join ', '))" }
  if ($Up -and $Job -eq "klqat") {
    # BARRERA (incidentes del 2026-12-07, ver LECCIONES_GPU_DE_PAGO.md): no se enciende una GPU de pago sin el preflight gratuito en verde para ESTE bundle.
    $pf = Join-Path $PSScriptRoot $Prof.preflight_file
    $bm = Join-Path (Join-Path $PSScriptRoot $Prof.bundle_dir) "bundle_manifest.json"
    $bd = Select-String -Path $vf -Pattern '^\s*bundle_dir\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($bd -and (($bd.Matches[0].Groups[1].Value -replace '^\./', '') -ne $Prof.bundle_dir)) { throw "El tfvars usa bundle_dir '$($bd.Matches[0].Groups[1].Value)' pero la familia $Family exige '$($Prof.bundle_dir)': se subiria el bundle equivocado." }
    if (-not (Test-Path $pf)) { throw "Falta $($Prof.preflight_file): ejecuta '$($Prof.preflight_cmd -replace '\{tanda\}', $Tanda)' (gratis, CUDA local) antes de -Up y lee LECCIONES_GPU_DE_PAGO.md." }
    if (-not (Test-Path $bm)) { throw "Falta $($Prof.bundle_dir)/bundle_manifest.json: ejecuta 'python $($Prof.bundle_builder)'." }
    $pfo = Get-Content $pf -Raw | ConvertFrom-Json
    if ($pfo.tanda -ne $Tanda) { throw "preflight_ok.json es de la tanda '$($pfo.tanda)', no de '$Tanda': repite el preflight para esta tanda." }
    if ($pfo.bundle_manifest_sha256 -ne (Get-FileHash $bm -Algorithm SHA256).Hash.ToLower()) { throw "El bundle cambio despues del preflight (hash distinto): repite el preflight de la familia ($($Prof.preflight_cmd -replace '\{tanda\}', $Tanda))." }
  }
  if ($Up -and (Get-StateList | Where-Object { $_ -notmatch $StageOnlyResources })) { throw "Hay recursos vivos en el state: haz -Fetch y -Destroy de la tanda anterior antes de -Up (un -Stage previo si se admite)." }
  if ($Up) { "`n$BillingNote" }
  $z = if ($Zone) { $Zone } else { "fr-par-2" }
  $tfArgs = @("-var-file=$vf", "-var", "zone=$z", "-var", "region=$($z.Substring(0, $z.LastIndexOf('-')))")
  if ($Type) { $tfArgs += @("-var", "instance_type=$Type") }
  terraform init -input=false | Out-Null
  if ($Plan) { terraform plan @tfArgs; exit $LASTEXITCODE }
  "`nTanda '$Tanda' en $z. El peor caso en EUR lo valida terraform (precondicion max_eur) y se muestra en el plan."
  if ($Yes) { terraform apply @tfArgs -input=false -auto-approve } else { terraform apply @tfArgs }   # -Yes = tu OK ya dado: no se pide 'yes' interactivo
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
  $ep = "https://s3.$($c.region).scw.cloud"
  $dest = ".\results\$($c.tanda)"
  $src = "s3://$($c.bucket)/out/$($c.tanda)/"
  if ($All) {
    aws s3 sync $src $dest --endpoint-url $ep --only-show-errors
  } else {
    # Todo menos los estados entrenados (cada .safetensors pesa ~1,4 GB): con la red local a ~5,8 MB/s no se bajan dos.
    aws s3 sync $src $dest --endpoint-url $ep --exclude "*.safetensors" --exclude "*.pt" --exclude "*.ptstate" --only-show-errors
    # Solo el estado que se exporta (final.json -> "export"); sin final.json (tope duro, aborto) el mejor y, si no, el ultimo.
    $want = $null
    if (Test-Path "$dest\$OutSub\final.json") { $want = Get-ExportFile (Get-Content "$dest\$OutSub\final.json" -Raw | ConvertFrom-Json) }
    $sizes = @{}
    foreach ($ln in (aws s3 ls "${src}$OutSub/" --endpoint-url $ep)) { if ($ln -match '^\S+\s+\S+\s+(\d+)\s+(\S+)$') { $sizes[$Matches[2]] = [int64]$Matches[1] } }
    if (-not $want -or -not $sizes.ContainsKey($want)) {
      $want = @($StatePattern.Replace("*", "best"), $StatePattern.Replace("*", "last")) | Where-Object { $sizes.ContainsKey($_) } | Select-Object -First 1
    }
    if ($want) {
      New-Item -ItemType Directory -Force -Path "$dest\$OutSub" | Out-Null
      "Descargando el estado entrenable: $want ($([math]::Round($sizes[$want] / 1GB, 2)) GiB)"
      aws s3 cp "${src}$OutSub/$want" "$dest\$OutSub\$want" --endpoint-url $ep --only-show-errors
      if ($LASTEXITCODE -ne 0 -or (Get-Item "$dest\$OutSub\$want").Length -ne $sizes[$want]) { throw "La descarga de $want no coincide con el tamano remoto: repite -Fetch (NO hagas -Destroy)." }
      "Estado verificado por tamano: $want"
    } else {
      "AVISO: no hay ningun $StatePattern en el bucket (Gate 0 abortado o fallo antes del primer checkpoint)."
    }
  }
  "Resultados en $PSScriptRoot\$dest (ignorado por git). exit_code del entrenamiento: $(if (Test-Path "$dest\exit_code.txt") { (Get-Content "$dest\exit_code.txt").Trim() } else { 'no escrito (tope duro o fallo)' })"
  "Siguiente: -Destroy"
  exit 0
}

function Get-TrainOutcome([string]$root, [string]$rd) {
  # ¿Termino bien? Solo con final.json DESCARGADO (-Fetch), rule success|completed, exit_code 0 y el estado exportado ya en local.
  $r = @{ clean = $false; rule = $null; reason = "" }
  $fj = Join-Path $rd "final.json"
  if (-not (Test-Path $fj)) { $r.reason = "no hay final.json descargado (fallo, Gate 0 abortado, o falta -Fetch)"; return $r }
  $f = Get-Content $fj -Raw | ConvertFrom-Json
  $r.rule = $f.rule
  $ec = Join-Path $root "exit_code.txt"
  if ((Test-Path $ec) -and ((Get-Content $ec -Raw).Trim() -ne "0")) { $r.reason = "exit_code del entrenamiento = $((Get-Content $ec -Raw).Trim())"; return $r }
  if ($f.rule -notin @("success", "completed")) { $r.reason = "el entrenamiento termino por '$($f.rule)': $($f.reason)"; return $r }
  $ef = Get-ExportFile $f
  $sf = if ($ef) { Join-Path $rd $ef } else { $null }
  if (-not $ef -or -not (Test-Path $sf) -or (Get-Item $sf).Length -eq 0) { $r.reason = "falta en local el estado exportado '$ef': haz -Fetch"; return $r }
  $r.clean = $true
  return $r
}

function Assert-NoCompute([string]$z, [string]$pid_) {
  # Verificacion POR API (proyecto de la tanda): 0 servidores, 0 volumenes (bloque), 0 IPs. Si queda algo, sale con codigo 1.
  $srv = @((Invoke-Scw Get "https://api.scaleway.com/instance/v1/zones/$z/servers?project=$pid_&per_page=100").servers)
  $vol = @((Invoke-Scw Get "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?project_id=$pid_").volumes)
  $ips = @((Invoke-Scw Get "https://api.scaleway.com/instance/v1/zones/$z/ips?project=$pid_&per_page=100").ips)
  "Verificado por API (proyecto $pid_, zona $z): $($srv.Count) servidores, $($vol.Count) volumenes, $($ips.Count) IPs."
  if ($srv.Count + $vol.Count + $ips.Count -gt 0) {
    foreach ($x in $srv) { "  QUEDA servidor $($x.name) ($($x.state))" }
    foreach ($x in $vol) { "  QUEDA volumen $($x.name) ($($x.id))" }
    foreach ($x in $ips) { "  QUEDA IP $($x.address)" }
    "ATENCION: queda computo/volumen facturando. NO se toca el bucket. Revisa la consola de Scaleway o repite -Destroy."
    exit 1
  }
}

function Get-RemoteStates($c) {
  # estados de entrenamiento conservados en el bucket: state_<modo>_step<N>.ptstate (nombre, tamano)
  $ep = "https://s3.$($c.region).scw.cloud"
  $o = @()
  foreach ($ln in @(aws s3 ls "s3://$($c.bucket)/out/$($c.tanda)/$OutSub/" --endpoint-url $ep 2>$null)) {
    if ($ln -match '^\S+\s+\S+\s+(\d+)\s+(state_\S+\.ptstate)$') { $o += [pscustomobject]@{ name = $Matches[2]; size = [int64]$Matches[1] } }
  }
  return $o
}

if ($PromoteState) {
  $c = Aws-Env
  $ep = "https://s3.$($c.region).scw.cloud"
  $st = @(Get-RemoteStates $c)
  if (-not $st.Count) { throw "No hay ningun state_*.ptstate en s3://$($c.bucket)/out/$($c.tanda)/$OutSub/ (la corrida no lo guardo o ya se vacio out/)." }
  $pick = $st | Sort-Object { if ($_.name -match 'step(\d+)') { [int]$Matches[1] } else { 0 } } | Select-Object -Last 1
  "Estado a promover: $($pick.name) ($([math]::Round($pick.size / 1GB, 2)) GiB)"
  aws s3 cp "s3://$($c.bucket)/out/$($c.tanda)/$OutSub/$($pick.name)" "s3://$($c.bucket)/input/resume/resume.pt" --endpoint-url $ep --only-show-errors
  if ($LASTEXITCODE -ne 0) { throw "Fallo la copia en el bucket." }
  $ok = @(aws s3 ls "s3://$($c.bucket)/input/resume/" --endpoint-url $ep | Where-Object { $_ -match "\s$($pick.size)\s+resume\.pt$" }).Count
  if (-not $ok) { throw "resume.pt no coincide en tamano con el original: no lo uses." }
  "OK: input/resume/resume.pt ($($pick.size) bytes) listo. Para continuar: USE_RESUME=1 en el train_command (el entrenador usa --resume-from; las tandas siguientes lo descargan con input/). -ClearOut ya no se negara (el estado esta tambien en input/resume/)."
  exit 0
}

if ($ClearOut) {
  $c = Aws-Env
  $rd = ".\results\$($c.tanda)\$OutSub"
  $states = @(Get-RemoteStates $c)
  $promoted = @(aws s3 ls "s3://$($c.bucket)/input/resume/" --endpoint-url "https://s3.$($c.region).scw.cloud" 2>$null | Where-Object { $_ -match 'resume\.pt$' }).Count
  if ($states.Count -and -not $promoted -and -not $Force) { throw "Hay un estado de entrenamiento en el bucket ($(($states | ForEach-Object { $_.name }) -join ', ')) y NO esta promovido a input/resume/. -ClearOut lo borraria: ejecuta -PromoteState primero, o usa -ClearOut -Force si quieres perderlo." }
  $have = (Test-Path "$rd\final.json") -or (Test-Path "$rd\gate0.json") -or @(Get-ChildItem $rd -Filter $StatePattern -ErrorAction SilentlyContinue).Count -gt 0
  if (-not $have -and -not $Force) { throw "No hay resultados descargados en ${rd}: haz -Fetch (y mira lo que salio) antes de vaciar out/ del bucket, o usa -ClearOut -Force." }
  aws s3 rm "s3://$($c.bucket)/out/$($c.tanda)/" --recursive --endpoint-url "https://s3.$($c.region).scw.cloud" --only-show-errors
  "out/$($c.tanda)/ vaciado. input/ (modelo y corpus) intacto: ya puedes reintentar -Up sin mezclar resultados."
  exit 0
}

if ($Destroy) {
  if ($KeepBucket -and $PurgeBucket) { throw "-KeepBucket y -PurgeBucket son excluyentes." }
  $tn = Get-TandaName
  $root = ".\results\$tn"
  $rd = "$root\$OutSub"
  $outcome = Get-TrainOutcome $root $rd
  $state = Get-StateList
  $compute = @($state | Where-Object { $_ -notmatch $StageOnlyResources })
  $keepDecl = Test-KeepBucketDeclared
  $mode = if ($PurgeBucket) { "purge" } elseif ($KeepBucket -or $keepDecl) { "keep" } elseif ($outcome.clean) { "full" } else { "keep" }
  $why = if ($PurgeBucket) { "-PurgeBucket explicito" } elseif ($KeepBucket) { "-KeepBucket explicito" } elseif ($keepDecl) { "la tanda declara '# keep_bucket = true' (tanda sonda: input/ se conserva siempre)" } elseif ($outcome.clean) { "el entrenamiento termino bien (rule=$($outcome.rule)) y el estado exportado esta descargado" } else { $outcome.reason }
  "Destroy de la tanda '$Tanda' ($tn):"
  "  SIEMPRE: $($compute.Count) recursos de computo/IAM/bundle del state + volumenes huerfanos por API + verificacion de 0 servidores/0 volumenes/0 IPs."
  "  BUCKET + proyecto: $(if ($mode -eq 'keep') { 'SE CONSERVAN' } else { 'SE DESTRUYEN' }) ($why)."
  if ($DryRun) { foreach ($x in $compute) { "    - $x" }; "[DryRun] no se ha destruido nada."; exit 0 }
  $z = if ($Zone) { $Zone } else { "fr-par-2" }
  $server = if ($TestDir) { $null } else { Get-Res "scaleway_instance_server" }
  if (-not $Zone -and $server) { $z = ($server.values.id -split "/")[0] }
  $pid_ = if ($TestDir) { "proj-test" } else { (Get-Res "scaleway_account_project").values.id }
  $tfv = @("-var-file=tandas\$Tanda.tfvars", "-var", "zone=$z", "-var", "region=$($z.Substring(0, $z.LastIndexOf('-')))")
  # Seguro del gasto de -PurgeBucket: si el bucket guarda un estado entrenado que NO esta descargado, hace falta -Force.
  if ($mode -eq "purge" -and -not $Force) {
    $cs = Aws-Env
    $rs = @(Get-RemoteStates $cs)
    if ($rs.Count) { throw "El bucket guarda un estado de entrenamiento ($(($rs | ForEach-Object { $_.name }) -join ', ')): -PurgeBucket lo borraria. Usa -Destroy -PurgeBucket -Force si de verdad quieres perderlo." }
  }
  if ($mode -eq "purge" -and -not $Force -and -not (@(Get-ChildItem $rd -Filter $StatePattern -ErrorAction SilentlyContinue).Count -gt 0)) {
    $c = Aws-Env
    $remote = @(aws s3 ls "s3://$($c.bucket)/out/$($c.tanda)/$OutSub/" --endpoint-url "https://s3.$($c.region).scw.cloud" 2>$null | Where-Object { $_ -match $StateRegex })
    if ($remote.Count -gt 0) { throw "El bucket guarda un estado entrenado SIN descargar ($($remote.Count) fichero/s): haz -Fetch primero, o usa -Destroy -PurgeBucket -Force si de verdad quieres perderlo." }
  }
  # 1) COMPUTO (siempre): instancia, volumen raiz, IP, grupo de seguridad, aplicacion/politica/clave IAM, bundle y objetos de entrada del state.
  if ($compute.Count) {
    "`n1) Destruyendo el computo del state (terraform pide 'yes')..."
    Invoke-Tf (@("destroy") + @($compute | ForEach-Object { "-target=$_" }) + $tfv + $(if ($Yes) { @("-input=false", "-auto-approve") } else { @() }))
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  } else { "`n1) No hay computo en el state." }
  # 2) El servidor se borra solo (watchdog) pero puede dejar su volumen raiz: bloquea el borrado del proyecto y sigue facturando. Fuera.
  foreach ($v in @((Invoke-Scw Get "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes?project_id=$pid_").volumes)) {
    "Borrando volumen huerfano $($v.name)"
    Invoke-Scw Delete "https://api.scaleway.com/block/v1alpha1/zones/$z/volumes/$($v.id)" | Out-Null
  }
  # 3) VERIFICACION POR API antes de tocar el bucket.
  "`n2) Verificando..."
  Assert-NoCompute $z $pid_
  # 4) BUCKET + proyecto + random_id
  if ($mode -eq "keep") {
    "`n*** BUCKET CONSERVADO *** ($why)"
    "    Se mantienen el proyecto, el bucket y input/ (modelo + corpus) = estado de -Stage: ~centimos/mes. Para reintentar: -ClearOut (tras -Fetch) y -Up, sin repetir la subida de ~41 min."
    "    Para abandonar y dejar la cuenta a cero: .\run.ps1 -Destroy -Tanda $Tanda -PurgeBucket"
  } else {
    "`n3) Destruyendo bucket + proyecto ($why) (terraform pide 'yes')..."
    Invoke-Tf (@("destroy") + $tfv + $(if ($Yes) { @("-input=false", "-auto-approve") } else { @() }))
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    "`nBucket y proyecto destruidos: cuenta a cero para esta tanda."
    if (-not $TestDir) { "Comprobacion global de servidores train-*..."; & $PSCommandPath -Verify -Zone $z }
  }
  exit 0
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
