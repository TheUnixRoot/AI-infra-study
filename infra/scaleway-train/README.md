# infra/scaleway-train — micro-tandas de entrenamiento en Scaleway

Una **tanda** = un proyecto dedicado + un bucket + una clave IAM acotada + **una** instancia GPU que descarga las entradas,
entrena en un contenedor, sube checkpoints al bucket y **se borra sola**. Después, `-Fetch` y `-Destroy` dejan la cuenta a
0 EUR/h. Patrón copiado de `b2bmodels/infra/realtime/bench-scaleway` (el mismo que ya se aplicó con éxito allí).

| Archivo | Para qué |
| :--- | :--- |
| `main.tf`, `variables.tf`, `outputs.tf`, `versions.tf` | Recursos y variables. El `apply` **falla** si el peor caso supera `max_eur`. |
| `user_data.sh.tftpl` | cloud-init: tope duro, subida periódica, `docker run`, borrado del servidor. |
| `run.ps1` | `-Preflight -Plan -Up -Status -Logs -Fetch -Destroy -Verify`. |
| `preflight.ps1` | Stock y cuota de GPU (no gasta). |
| `bundle/probe_gpu.py` | Tanda 0: mide TFLOPS BF16/FP32/TF32 y ancho de banda reales por SKU. |
| `tandas/*.tfvars` | Una por tanda (`tanda0_probe`, plantilla `tanda1_template`, **`tanda1_heal`**: healing Nivel 1, nunca aplicada; su `bundle_dir` es [`b3_4_qwen4_9b_surgery/train/`](../../b3_4_qwen4_9b_surgery/train/run_heal.sh)). |
| [`HEALING_N1_DESIGN.md`](HEALING_N1_DESIGN.md) | Especificación (**solo diseño, nada aplicado**) del healing Nivel 1 de `Qwen4-9B-v2-BF16` en 1× H100: compatibilidad de stack, VRAM, parámetros entrenables, datos, Gate 0 y Tanda 1 con criterios de parada. |

## Flujo (siempre a mano, desde tu terminal)

```powershell
$env:SCW_ACCESS_KEY="..."; $env:SCW_SECRET_KEY="..."; $env:SCW_DEFAULT_ORGANIZATION_ID="..."   # o -EnvFile / SCW_ENV_FILE
.\run.ps1 -Preflight                                   # qué hay en stock y con cuota
.\run.ps1 -Plan -Tanda tanda0_probe -Type L4-1-24G     # sin gasto: muestra recursos y peor caso
.\run.ps1 -Stage -DryRun -Tanda tanda1_heal            # SIN credenciales ni red: valida v2 + corpus y estima la subida
.\run.ps1 -Stage -Tanda tanda1_heal                    # SOLO proyecto + bucket y subida de v2 (16,8 GiB) + corpus; sin GPU
.\run.ps1 -Up   -Tanda tanda0_probe -Type L4-1-24G     # pide "yes" (nunca -auto-approve)
.\run.ps1 -Status ; .\run.ps1 -Logs                    # seguimiento
.\run.ps1 -Fetch  -Tanda tanda0_probe                  # results\<tanda>\ (probe_gpu.json, run.log, checkpoints)
.\run.ps1 -Destroy -Tanda tanda1_heal                # SIEMPRE: instancia, volúmenes, IP, IAM y bundle fuera, verificado por API (0 servidores, 0 volúmenes, 0 IPs)
                                                       # + bucket y proyecto SOLO si el entrenamiento terminó bien (final.json descargado con -Fetch); si falló o abortó se CONSERVAN
.\run.ps1 -Destroy -Tanda tanda1_heal -KeepBucket     # conserva el bucket aunque todo fuera bien (p. ej. validar v3 en local antes de una Tanda 2)
.\run.ps1 -Destroy -Tanda tanda1_heal -PurgeBucket    # borra también bucket y proyecto tras un fallo (abandonar); con estado entrenado sin descargar exige -Force
.\run.ps1 -ClearOut -Tanda tanda1_heal                # tras -Fetch, vacía out/<tanda>/ del bucket para reintentar -Up sin mezclar resultados (input/ intacto)
```

## Salvaguardas

- **Tope de gasto en el plan:** `peor caso = tarifa × ceil((max_minutes + boot_overhead) / g) × g / 60` con `g = billing_granularity_minutes`
  (**1 = facturación por minuto, por defecto**; 60 = horas completas); si `> max_eur`, terraform se niega. Evidencia de la facturación por
  minuto: la corrida de H100 de `b3_5_bonsai_lora_agents` cobró 1,27 € por ~27 min (no una hora), y el catálogo público da el precio por minuto.
  **Verifícalo igualmente en la consola antes del primer `-Up`** (`run.ps1` lo recuerda en `-Stage` y en `-Up`).
- **Tope de tiempo:** watchdog en la instancia (`max_minutes`) que sube lo que haya y borra el servidor por API.
- **Subida periódica** de `out/` y del log (cada 5 min): si algo falla, los checkpoints ya están fuera.
- **Sin SSH** (grupo de seguridad con entrada denegada): el log sale por el bucket (`-Logs`).
- **Una sola tanda viva:** `-Up` se niega si el state no está vacío.
- **Una GPU parada también factura:** por eso el final es siempre un DELETE. `-Destroy` separa lo caro de lo barato con la misma frontera que `-Stage`:
  el cómputo (instancia, volumen raíz y huérfanos, IP, IAM, bundle) se destruye **siempre** y se verifica por API (0 servidores, 0 volúmenes, 0 IPs); el
  bucket + proyecto + `random_id` (céntimos/mes) se destruyen solo si el entrenamiento terminó bien y está descargado, y se **conservan** si falló o abortó,
  para reintentar `-Up` sin repetir la subida de ~41 min. `-KeepBucket` / `-PurgeBucket` fuerzan cualquiera de los dos lados.
- Credenciales solo del entorno o de un fichero `SCW_*`; nunca se imprimen ni se guardan. `hf_token` es opcional y, si se
  usa, queda en `user_data` y en el state local: déjalo vacío si el streaming anónimo basta.

## Estado de validación

Hecho **sin credenciales y sin crear nada**: `terraform init/validate/fmt` OK, plantilla renderizada con y sin
`hf_token`/`resume` y comprobada con `bash -n`, `run.ps1`/`preflight.ps1` sin errores de sintaxis, `probe_gpu.py` en CPU.

**NO probado** (requiere cuenta y gasto): `plan`/`apply` reales, que la imagen y el contenedor existan, la política IAM,
el borrado de volúmenes y el `-Fetch`.

## Decisión de patrón: UNA instancia objetivo, smoke + entrenamiento encadenados

**Se descartan las 3 sondas independientes (L4 / L40S / H100)** como Tanda 0 *si se confirma el mínimo de facturación de
60 min*: con él, cada sonda cuesta ≥ 1 h de tarifa (≈ 5 EUR las tres en el peor caso) solo para decidir un SKU.
Patrón acordado en su lugar:

1. Verificar en la consola de Scaleway la tarifa y la granularidad de facturación vigentes (no fiarse de este README).
2. Elegir **un solo SKU objetivo** con el estudio de VRAM / €/token (sin gastar).
3. Lanzar **una instancia** cuyo `train_command` encadena: smoke de ~5 min (GPU, VRAM, `tok/s` reales, pasos
   de entrenamiento mínimos) → si pasa, el entrenamiento real **en la misma sesión**, sin pagar otra hora de arranque.
   El smoke debe salir con código ≠ 0 si algo falla (`set -e` ya corta el encadenado). `probe_gpu.py` queda como
   primer paso del smoke, no como tanda propia.
4. El tope sigue siendo `max_minutes` / `max_eur`; `-Fetch` y `-Destroy` al terminar.

Si Scaleway ya factura por minuto, la sonda suelta de 5 min vuelve a ser razonable y este punto se revisa.

## Verificar ANTES del primer `-Up`

1. **Facturación vigente.** `b2bmodels` documentaba un mínimo de 60 minutos, pero la corrida de H100 de `b3_5` cobró 1,27 € por ~27 min
   (por minuto). Es evidencia, no prueba: confírmalo en la consola. Si fuese por horas, pon `billing_granularity_minutes = 60` y un aborto
   del Gate 0 costaría una hora entera.
2. **Tarifas** de `eur_per_hour`: ahora son las del catálogo público leído el 2026-12-06 en `b3_5` (H100 0,047775 €/min = 2,8665 €/h ·
   L40S 1,4699 · L4 0,7875), contra la consola.
3. **Imagen GPU OS** (`ubuntu_jammy_gpu_os_12`): ya arrancó en `b3_5` (H100 PCIe, driver 580.178.04); `scw marketplace image list | grep gpu`.
4. **Contenedor:** `variables.tf` lo fija por digest (`pytorch/pytorch@sha256:1262abc8…`, 2.14.1-cuda12.6-cudnn9-runtime, resuelto en
   Docker Hub el 2026-12-06): es el que ya corrió en la H100 de `b3_5` (`results/run1/env_freeze.txt`).
5. **Cuota y stock** con `-Preflight`: una organización nueva tiene cuota 0 en toda GPU.
6. `aws` CLI en el PATH local (lo usan `-Fetch` y `-Logs`).

## Tanda 1+

Hasta que no exista `train/qat_kl_recover.py` y se haya elegido SKU con los datos de la Tanda 0 (`€/TFLOP-h = tarifa /
tflops_bf16`, y bandwidth para la fase memory-bound), `tanda1_template.tfvars` es solo una plantilla. Para `--resume-from`
usa `resume_checkpoint` (llega al contenedor como `$RESUME_FROM`). Los modelos grandes (Qwen3.5-2B F16, ~3,6 GB) se
descargan desde HF dentro de la instancia, no con `input_files`.
