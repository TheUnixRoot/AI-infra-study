<#
  Comprobacion OBLIGATORIA entre `run.ps1 -Fetch -All` y `run.ps1 -Destroy` (leccion del 2026-12-09: los .ptstate del 4B y de Gemma E2B nunca llegaron al bucket y no nos enteramos hasta destruir).

    .\verify_outputs.ps1 -Tanda moe_gemma4_t0

  Lee las credenciales de SCW_ACCESS_KEY / SCW_SECRET_KEY (nunca las imprime) y el bucket del state de terraform. Falla (exit 1) si:
    - algun objeto de out/<tanda>/ no esta en results\<tanda> con el MISMO tamano (descarga incompleta), o
    - hay subidas multiparte SIN completar en el bucket (un fichero que la instancia no pudo subir: p. ej. por el limite de 1000 partes), o
    - el bucket no tiene ningun objeto bajo out/<tanda>/.
  No borra nada.
#>
param([Parameter(Mandatory = $true)][string]$Tanda)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$tfv = Join-Path $root "tandas\$Tanda.tfvars"
if (-not (Test-Path $tfv)) { throw "No existe $tfv" }
$txt = Get-Content $tfv -Raw
$name = [regex]::Match($txt, '(?m)^\s*tanda\s*=\s*"([^"]+)"').Groups[1].Value
$fam = [regex]::Match($txt, '(?m)^\s*#\s*model_family\s*=\s*([a-z0-9_]+)').Groups[1].Value
if (-not $fam) { $fam = "qwen35" }
$prof = Get-Content (Join-Path $root "families\$fam.json") -Raw | ConvertFrom-Json
$ws = $prof.terraform_workspace
if ($ws -and $ws -ne "default") { $sp = Join-Path $root "terraform.tfstate.d\$ws\terraform.tfstate" } else { $sp = Join-Path $root "terraform.tfstate" }
if (-not (Test-Path $sp)) { throw "No hay state de terraform en $sp (nada aplicado o ya destruido)" }
$st = Get-Content $sp -Raw | ConvertFrom-Json
$b = @($st.resources | Where-Object { $_.type -eq "scaleway_object_bucket" }) | Select-Object -First 1
$p = @($st.resources | Where-Object { $_.type -eq "scaleway_account_project" }) | Select-Object -First 1
if (-not $b) { throw "El state no tiene bucket: nada que verificar" }
$bn = [string]$b.instances[0].attributes.name; $rg = [string]$b.instances[0].attributes.region; $pj = [string]$p.instances[0].attributes.id
if (-not $env:SCW_ACCESS_KEY -or -not $env:SCW_SECRET_KEY) { throw "Faltan SCW_ACCESS_KEY / SCW_SECRET_KEY en el entorno" }
$env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$pj"; $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY; $env:AWS_DEFAULT_REGION = $rg
$ep = "https://s3.$rg.scw.cloud"
$prefix = "out/$name/"
$remote = @{}
foreach ($ln in (aws s3 ls "s3://$bn/$prefix" --recursive --endpoint-url $ep)) {
  if ($ln -match '^\S+\s+\S+\s+(\d+)\s+(.+)$') { $remote[$Matches[2].Substring($prefix.Length)] = [int64]$Matches[1] }
}
$dest = Join-Path $root "results\$name"
$problems = @()
if ($remote.Count -eq 0) { $problems += "el bucket no tiene ningun objeto bajo $prefix" }
foreach ($k in $remote.Keys) {
  $lp = Join-Path $dest ($k -replace '/', '\')
  if (-not (Test-Path $lp)) { $problems += "falta en local: $k"; continue }
  if ((Get-Item $lp).Length -ne $remote[$k]) { $problems += "tamano distinto: $k (local $((Get-Item $lp).Length) != remoto $($remote[$k]))" }
}
$mp = aws s3api list-multipart-uploads --bucket $bn --endpoint-url $ep --query "Uploads[].Key" --output text
if ($mp -and $mp.Trim() -and $mp.Trim() -ne "None") { $problems += "subidas multiparte SIN completar (el fichero no llego al bucket): $($mp.Trim())" }
$total = ($remote.Values | Measure-Object -Sum).Sum
if ($problems.Count) {
  "FALLO: $($problems.Count) problema(s). NO ejecutes -Destroy."
  $problems | ForEach-Object { "  - $_" }
  exit 1
}
"OK: $($remote.Count) objetos ($([math]::Round($total / 1GB, 2)) GiB) coinciden en tamano con results\$name y no hay subidas multiparte pendientes. Ya puedes ejecutar -Destroy."
exit 0
