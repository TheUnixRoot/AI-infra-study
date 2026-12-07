# Lecciones de las corridas de GPU de pago (leer ANTES de cada `-Up`)

Cada incidente costó dinero real. Aquí queda el registro y la lista de comprobaciones que los habría evitado. Se actualiza en cada incidente nuevo.

## Registro de incidentes

| # | Fecha | Trabajo | Qué falló | Causa raíz | Coste | Quién lo debió cazar |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 1 | 2026-12-06 | Healing Qwen4-9B (H100), intento 1 | `model.train()` abortó en 154 s | Con el paquete `kernels` instalado, `transformers` intenta descargar kernels del Hub al llamar a `train()`; `HF_HUB_OFFLINE=1` lo bloquea | ≈ 0,15 € | Un test de arranque con `HF_HUB_OFFLINE=1` y `train()` (se añadió `USE_HUB_KERNELS=NO` + test de regresión) |
| 2 | 2026-12-07 | KL-QAT Qwen3.5-2B, Tanda 0, intento 1 | Gate 0 `rc=3` (`gate0_2b_like`, `gate0_4b_like`) | (a) `FoldSpec.H`/`signs` eran tensores sueltos (no buffers): `model.to(cuda)` no los movía → `mat2 is on cpu`. (b) `check_v_order` hace un forward en CPU con el backend global `fla` (Triton) → `Pointer argument cannot be accessed from Triton (cpu tensor?)` | ≈ 0,37 € (7,7 min de servidor) | Una prueba local en **CUDA** (hay una GTX 1050) y una prueba que emule la restricción de Triton |
| 3 | 2026-12-07 | Misma Tanda 0, limpieza | `-Destroy` falló dos veces con el servidor ya parado | (a) PowerShell 5.1: `run.ps1 ... 2>&1` convierte el stderr de `terraform` (aviso de `-target`) en error terminante y aborta antes de destruir. (b) El proveedor `terraform-provider-scaleway` 2.89.0 entra en **pánico** (`makeslice: cap out of range`) al refrescar un servidor en estado `stopped` | ≈ 0,2 € evitables | Procedimiento de limpieza probado; no usar `2>&1` con terraform |

## Hechos que hay que recordar

- Una GPU **parada (`stopped`) también factura** en Scaleway. El watchdog de la instancia hace `terminate`, pero con volumen de bloque el servidor puede quedar `stopped`: hay que borrarlo.
- Si `terraform destroy` falla o hace pánico: borrar por API en este orden y **verificar 0/0/0**: `DELETE instance/v1/zones/<z>/servers/<id>` → esperar ~8 s → `DELETE block/v1alpha1/zones/<z>/volumes/<id>` → `DELETE instance/v1/zones/<z>/ips/<id>`. Después repetir `run.ps1 -Destroy` (sin `2>&1`): el servidor ya no existe y terraform destruye IAM/bundle sin pánico.
- **Nunca** encadenar `2>&1` a `run.ps1`/`terraform` en PowerShell 5.1 con `$ErrorActionPreference = "Stop"`. Lanzar con `Start-Process -RedirectStandardOutput/-RedirectStandardError` y leer los ficheros.
- Gate 0 funciona como diseñado: abortó en ~3 min con 0,37 € de coste. El fallo está en no haber agotado antes las pruebas gratuitas.
- Las pruebas offline en CPU **no ven** los fallos de dispositivo ni de Triton. Triton/`fla` no corre en la GTX 1050 (`sm_61`), pero CUDA con el backend `torch` sí.

## Lista de comprobación antes de CADA `-Up` (todas a 0 €)

1. `python infra/scaleway-train/preflight_paid_run.py` en verde. Hace, en este orden y se detiene en el primer fallo:
   `py_compile` · tests unitarios del paquete (`verify_offline.py`) · **Gate 0 en CUDA local** con el backend `torch` · **Gate 0 en CUDA local con `fla_stub`** (emula la restricción de Triton: todo tensor debe estar en CUDA) · manifiesto del paquete · bundle reconstruido y verificado · peor caso en EUR ≤ tope.
   Escribe `infra/scaleway-train/preflight_ok.json` con el hash del bundle; `run.ps1 -Job klqat -Up` **se niega** sin él o si el bundle cambió después.
2. Leer la tabla de incidentes de arriba y comprobar que ninguna causa raíz aplica al cambio actual.
3. Un solo paso de pago a la vez; tras cada paso, parar, mirar y decidir. Nunca encadenar `-Stage` → `-Up` → reintento sin revisar.
4. Si la corrida falla: **primero destruir** (`-Destroy`, o la vía por API de arriba) y verificar 0/0/0; **después** analizar. Cada minuto parado factura.
5. Tras un fallo: reproducir en local, corregir, añadir el caso a esta lista y a los tests, y pedir OK antes de reintentar.

## Pendiente de verificar solo con GPU de pago

- El camino real de `fla` (Triton) en la H100: `gdn_parity` pasó (error relativo 0,0038 frente a PyTorch), pero el `fwd_bwd` completo con `fla` aún no se ha ejecutado.
