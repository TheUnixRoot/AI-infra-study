<#
  Entre la Tanda 0 (PHASE=prune) y la Tanda 1 (PHASE=heal) de la familia `moe_gemma4`: copia DENTRO del bucket (copia en el servidor, sin bajar ni subir nada desde casa) lo que la Tanda 1 necesita
  de la salida de la Tanda 0 a input/, que es lo que la instancia descarga al arrancar:

      out/<tanda>/klqat/K<K>/pruned/*   ->  input/pruned/K<K>/      (podados SIN ENTRENAR, por cada variante de VARIANTS en el tfvars)
      out/<tanda>/klqat/cache/*         ->  input/cache/           (cache top-64 del profesor)

    .\promote_moe.ps1 -Tanda moe_gemma4_t1 [-DryRun]

  Despues comprueba que CADA objeto copiado existe en el destino con el mismo tamano. No borra nada. Lee SCW_ACCESS_KEY / SCW_SECRET_KEY del entorno (nunca los imprime).
#>
param([Parameter(Mandatory = $true)][string]$Tanda, [switch]$DryRun)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$tfv = Join-Path $root "tandas\$Tanda.tfvars"
if (-not (Test-Path $tfv)) { throw "No existe $tfv" }
$txt = Get-Content $tfv -Raw
$name = [regex]::Match($txt, '(?m)^\s*tanda\s*=\s*"([^"]+)"').Groups[1].Value
$fam = [regex]::Match($txt, '(?m)^\s*#\s*model_family\s*=\s*([a-z0-9_]+)').Groups[1].Value
if ($fam -ne "moe_gemma4") { throw "Este script es solo de la familia moe_gemma4 (el tfvars declara '$fam')" }
$variants = @([regex]::Match($txt, "VARIANTS='([\d ]+)'").Groups[1].Value -split '\s+' | Where-Object { $_ })
if (-not $variants.Count) { throw "No encuentro VARIANTS='...' en el train_command de $Tanda" }
$prof = Get-Content (Join-Path $root "families\$fam.json") -Raw | ConvertFrom-Json
$ws = $prof.terraform_workspace
$sp = Join-Path $root "terraform.tfstate.d\$ws\terraform.tfstate"
if (-not (Test-Path $sp)) { throw "No hay state de terraform en $sp (nada aplicado o destruido con -PurgeBucket)" }
$st = Get-Content $sp -Raw | ConvertFrom-Json
$b = @($st.resources | Where-Object { $_.type -eq "scaleway_object_bucket" }) | Select-Object -First 1
$p = @($st.resources | Where-Object { $_.type -eq "scaleway_account_project" }) | Select-Object -First 1
if (-not $b) { throw "El state no tiene bucket" }
$bn = [string]$b.instances[0].attributes.name; $rg = [string]$b.instances[0].attributes.region; $pj = [string]$p.instances[0].attributes.id
if (-not $env:SCW_ACCESS_KEY -or -not $env:SCW_SECRET_KEY) { throw "Faltan SCW_ACCESS_KEY / SCW_SECRET_KEY en el entorno" }
$env:AWS_ACCESS_KEY_ID = "$($env:SCW_ACCESS_KEY)@$pj"; $env:AWS_SECRET_ACCESS_KEY = $env:SCW_SECRET_KEY; $env:AWS_DEFAULT_REGION = $rg
$ep = "https://s3.$rg.scw.cloud"
$pairs = @()
foreach ($k in $variants) { $pairs += ,@("out/$name/klqat/K$k/pruned/", "input/pruned/K$k/") }
$pairs += ,@("out/$name/klqat/cache/", "input/cache/")

function Get-Listing([string]$prefix) {
  $h = @{}
  foreach ($ln in (aws s3 ls "s3://$bn/$prefix" --recursive --endpoint-url $ep)) {
    if ($ln -match '^\S+\s+\S+\s+(\d+)\s+(.+)$') { $h[$Matches[2].Substring($prefix.Length)] = [int64]$Matches[1] }
  }
  return $h
}
$problems = @()
foreach ($pr in $pairs) {
  $src, $dst = $pr
  $s = Get-Listing $src
  if ($s.Count -eq 0) { $problems += "no hay nada en s3://$bn/$src (la Tanda 0 no dejo esa salida)"; continue }
  $gib = [math]::Round((($s.Values | Measure-Object -Sum).Sum) / 1GB, 2)
  "$src -> $dst : $($s.Count) objetos, $gib GiB"
  if ($DryRun) { continue }
  aws s3 cp "s3://$bn/$src" "s3://$bn/$dst" --recursive --endpoint-url $ep --only-show-errors
  if ($LASTEXITCODE -ne 0) { $problems += "fallo la copia $src -> $dst"; continue }
  $d = Get-Listing $dst
  foreach ($key in $s.Keys) {
    if (-not $d.ContainsKey($key)) { $problems += "falta en destino: $dst$key" }
    elseif ($d[$key] -ne $s[$key]) { $problems += "tamano distinto en destino: $dst$key ($($d[$key]) != $($s[$key]))" }
  }
}
if ($problems.Count) { "FALLO:"; $problems | ForEach-Object { "  - $_" }; exit 1 }
if ($DryRun) { "[DryRun] no se copio nada." } else { "OK: entradas de la Tanda 1 listas en el bucket (variantes: $($variants -join ', ')). Siguiente: preflight de $Tanda y, con tu OK, -Up." }
exit 0
