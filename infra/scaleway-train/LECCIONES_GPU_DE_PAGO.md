# Lecciones de las corridas de GPU de pago (leer ANTES de cada `-Up`)

Cada incidente costó dinero real. Aquí queda el registro y la lista de comprobaciones que los habría evitado. Se actualiza en cada incidente nuevo.

## Registro de incidentes

| # | Fecha | Trabajo | Qué falló | Causa raíz | Coste | Quién lo debió cazar |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 1 | 2026-12-06 | Healing Qwen4-9B (H100), intento 1 | `model.train()` abortó en 154 s | Con el paquete `kernels` instalado, `transformers` intenta descargar kernels del Hub al llamar a `train()`; `HF_HUB_OFFLINE=1` lo bloquea | ≈ 0,15 € | Un test de arranque con `HF_HUB_OFFLINE=1` y `train()` (se añadió `USE_HUB_KERNELS=NO` + test de regresión) |
| 2 | 2026-12-07 | KL-QAT Qwen3.5-2B, Tanda 0, intento 1 | Gate 0 `rc=3` (`gate0_2b_like`, `gate0_4b_like`) | (a) `FoldSpec.H`/`signs` eran tensores sueltos (no buffers): `model.to(cuda)` no los movía → `mat2 is on cpu`. (b) `check_v_order` hace un forward en CPU con el backend global `fla` (Triton) → `Pointer argument cannot be accessed from Triton (cpu tensor?)` | ≈ 0,37 € (7,7 min de servidor) | Una prueba local en **CUDA** (hay una GTX 1050) y una prueba que emule la restricción de Triton |
| 3 | 2026-12-07 | Misma Tanda 0, limpieza | `-Destroy` falló dos veces con el servidor ya parado | (a) PowerShell 5.1: `run.ps1 ... 2>&1` convierte el stderr de `terraform` (aviso de `-target`) en error terminante y aborta antes de destruir. (b) El proveedor `terraform-provider-scaleway` 2.89.0 entra en **pánico** (`makeslice: cap out of range`) al refrescar un servidor en estado `stopped` | ≈ 0,2 € evitables | Procedimiento de limpieza probado; no usar `2>&1` con terraform |
| 4 | 2026-12-10 | `qwen4_l4_smoke` (`L4-1-24G`, `pl-waw-2`) | `waiting for server failed: insufficient permissions: read servers` | Al crear un proyecto nuevo y lanzar una instancia en otra región (`pl-waw-2`) a los ~8 s, la propagación IAM entre regiones no había terminado al empezar el polling de Terraform; la instancia sí llegó a crearse y hubo que destruirla de inmediato | ≤ 0,02 € (~29 s) | Esperar propagación IAM (`time_sleep` 25 s tras `scaleway_account_project`) y comprobar siempre si el servidor se creó antes de darlo por fallido |
| 5 | 2026-12-10 | `qwen4_l4_smoke` (`L4-1-24G`, `fr-par-1`) | Todos los workers fallaron en 3 s con `rc=1` | En la imagen `pytorch/pytorch@sha256:1262abc8...`, `python` es Conda (`/opt/conda/bin/python` con `torch` + CUDA), pero `python3` apunta al sistema `/usr/bin/python3` (sin `torch`). Además el subproceso no volcaba `stderr` a `logs/` | ≈ 0,04 € (~3 min) | Usar `python` (comprobando `torch.cuda.is_available()` antes de correr) y capturar `stdout+stderr` del worker en `worker.log` y `logs/` |
| 6 | 2026-12-10 | `qwen4_l4_smoke` (`L4-1-24G`, `fr-par-1`) | `ImportError: ... requires xgrammar` en `AutoTokenizer.from_pretrained` | `tokenization_qwen4.py` importa `from xgrammar import TokenizerInfo` (`dynamic_module_utils.check_imports`) y `xgrammar` no estaba en `requirements.txt` (solo se había comprobado `tiktoken`) | ≈ 0,04 € (~3 min) | Probar `AutoTokenizer.from_pretrained(..., trust_remote_code=True)` en local e inspeccionar todos los `import` del código remoto del modelo antes de `-Up` |
| 7 | 2026-12-11 | `qwen4_l40s_vllm` (`L40S-1-48G`, `pl-waw-2`) | `waiting for server failed: insufficient permissions: read servers` tras `time_sleep = 25s` | Al crear un proyecto nuevo en `fr-par` y lanzar `L40S-1-48G` en Varsovia (`pl-waw-2`), 25 s de `time_sleep.iam_propagation` fueron insuficientes para replicar permisos cross-region antes del polling de Terraform (la VM llegó a crearse ~19 s y se destruyó de inmediato: `10 destroyed`, `0/0/0`) | ≤ 0,03 € (< 1 min) | Subir `time_sleep.iam_propagation` a `60s` (coste `0 €` antes de crear la VM) para despliegues cross-region en `pl-waw-2` |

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

## Tanda 0 de KL-QAT (reintento, 2026-12-07): resultado y lecciones

Con las dos correcciones y el preflight en verde, la Tanda 0 pasó limpia (servidor 18:50 → ~19:00, **≈ 0,45 €**; con el intento fallido, ≈ 0,8 € en total, estimado por minutos × tarifa: verificar en la consola). El servidor se borró solo y `-Destroy` verificó 0/0/0 a la primera.

| Medido en la H100 | Valor |
| :-- | --: |
| Gate 0 (`fla 0.6.1` real, paridad `fla` vs PyTorch, `fwd_bwd`, señal de aprendizaje, 2B-like y 4B-like) | todo `PASS` (error relativo `gdn_parity` 0,0038) |
| Throughput de entrenamiento (pasos 1-6, 65 536 tokens/paso, `micro_rows` 4) | **4 464 tok/s** (mediana; 4 436-4 481) ≈ 11 % de MFU |
| Pico de VRAM (`max_memory_allocated` en el gate) | **26,8 GiB** de 80 (estimación previa 48-55 GiB: sobraba) |
| Evaluación completa en el paso 0 (131 072 tokens) | ≈ 17 s; KL(t‖s) 1,868; PPL held-out 29,5 (texto 82,0 · chat 24,9 · código 34,0 · razonamiento 10,8) |
| Arranque hasta el primer paso | ≈ 7,1 min (imagen, `pip`, carga de los GGUF, Gate 0, gate del minuto 2) |

Lecciones nuevas:
- **El gate del minuto 2 tardó 108 s con un límite de 120 s** (autotune/compilación de Triton): margen insuficiente y falso aborto probable en la Tanda 1. Se sube a `--gate-seconds 240` (`EXTRA_ARGS` en el tfvars de la Tanda 1).
- Vaciar `out/<tanda>/` del bucket (`-ClearOut`) **justo después de `-Up`** evita leer logs de la corrida anterior; el `-Fetch` no borra ficheros locales viejos (`exit_code.txt` y `timings.jsonl` locales eran de la tanda fallida: la verdad está en `run.log`).
- La estimación analítica de VRAM de `klqat_train.py estimate` fue conservadora (55 GiB frente a 26,8 medidos): usar el valor medido para decidir `micro_rows`.

## Tanda 1 de KL-QAT (2026-12-07): terminó en el paso 300/427 por la regla `success` (cosine a medias)

- **Qué pasó:** la corrida paró sola en el paso 300 con `rule: success` (`KL 0.9042 <= 0.5 x KL del paso 0` en 2 evaluaciones completas seguidas: pasos 200 y 300). Es el valor por defecto `success_kl_ratio = 0.5` del `StopController`. El `lr_factor` era 0,302 en el paso 300 (habría llegado a 0,1 en el 427): el cosine decay quedó a medias, justo lo que se quería evitar.
- **Causa raíz:** al calibrar la Tanda 1 sólo se calcularon pasos, tiempo y euros; **no se revisaron las reglas de parada del entrenador**. Una regla `success` pensada como atajo de ahorro cortó la corrida de una sola pieza.
- **Coste:** ≈ 4,0 € (84 min de H100), menos que los ~6 € previstos.
- **Regla nueva:** antes de lanzar una corrida que debe completar su schedule, listar TODAS las reglas de parada (`success`, `plateau`, `worsen`, `overfit`, `abort`, tiempo y euros) y decidir para cada una si debe estar activa. Para un ciclo completo: `--success-kl-ratio 0` (o desactivar) y dejar sólo divergencia, tiempo y euros. Añadido como comprobación del preflight (pendiente de automatizar: el preflight debería fallar si `EXTRA_ARGS` no fija la política de parada).
- **No reanudable:** `run_klqat.sh` borra `resume.pt` (9 GB) y no se sube; sólo quedan `pack_best`/`pack_last` (niveles ternarios + escalas fp16, sin latentes fp32 ni estado del optimizador). Continuar desde el paso 300 sería una corrida nueva con warm start desde el pack, no una reanudación exacta.

## Estado de entrenamiento: se guarda SIEMPRE (por defecto) y no se pierde por accidente

Motivo: la Tanda 1 no guardó su estado interno y continuar costó repetir 300 pasos (~4 €). Desde ahora `run_klqat.sh` guarda el estado de entrenamiento en el bucket al terminar (**por defecto `full`, con Adam**; el usuario lo prefiere y acepta purgar el bucket entero cuando todo esté validado):

| `KEEP_STATE` | Qué guarda | Tamaño (2B / 4B, estimado) | Continuación |
| :-- | :-- | :-: | :-- |
| `lite` | latentes fp32 + escalas, sin Adam | ≈ 8,9 / 18 GiB | con calentamiento corto (Adam se reinicia) |
| `full` (**por defecto desde 2026-12-07, decision del usuario**) | además momentos de Adam | ≈ 26,7 / 54 GiB | exacta, bit a bit |
| `none` | nada (la sonda de la Tanda 0 usa este por defecto) | 0 | solo desde el pack (niveles ternarios), débil |

- Queda como `out/<tanda>/klqat/state_<modo>_step<N>.ptstate` **dentro del bucket**: no se baja a casa (`-Fetch` lo excluye; `-Fetch -All` sí) y cuesta céntimos al mes (tarifa a verificar). Guardarlo tarda ~1-2 min en la instancia.
- **Salvaguardas (probadas):** `-ClearOut` y `-Destroy -PurgeBucket` se niegan a borrarlo si no está promovido a `input/resume/` (o con `-Force`).
- **Continuar en otra tanda:** `run.ps1 -Job klqat -PromoteState -Tanda <t>` copia el de mayor paso a `input/resume/resume.pt` *dentro del bucket* (sin transferencia local); después `USE_RESUME=1` en el `train_command` y el entrenador usa `--resume-from`. El preflight comprueba que `disk_gb` cabe el estado.
- Los scripts fuente ya están actualizados; el bundle de una corrida en curso no se toca. La próxima corrida lo recoge al ejecutar `preflight_paid_run.py` (que reconstruye el bundle).
- **Coste de `full`:** ≈ 27 GiB que escribir y subir al final (unos minutos de instancia, ≈ +0,3 €) y unos 27 GiB en el bucket hasta la purga. `disk_gb` ≥ 87 (el preflight lo exige).
- **La Tanda 2 en curso** se lanzó con el bundle anterior (`KEEP_LATENT=1` = `lite`): dejará un `state_lite`/`latent_state_lite.ptstate`; el defecto `full` rige desde la siguiente corrida.
- **Purga final:** cuando todo esté validado, `run.ps1 -Job klqat -Destroy -PurgeBucket -Force -Tanda <t>` borra bucket, proyecto y estado (el `-Force` es la confirmación explícita de perderlo).


## Plan de eficiencia para el KL-QAT del 4B (decidir ANTES de pagar; 2026-12-08)

Observación de la Tanda 2 del 2B: pico medido **26,8 GiB de 80**, ~4.460 tok/s ≈ 11 % de MFU. Qué se concluye y qué no:

- **`micro_rows` es solo rendimiento/memoria, no optimización.** En `klqat_train.py` las filas por paso son fijas (`--rows`) y `micro_rows` es el tamaño del micro-lote de la acumulación de gradiente (cada micro-lote pesa `filas/n`). El gradiente acumulado es el mismo salvo orden de sumas en coma flotante. Aun así, la orden del usuario de no tocar hiperparámetros en las tandas del 2B no cubre el 4B: se confirma antes de usarlo.
- **El margen del 4B NO es 53 GiB.** Los parámetros se duplican (estado estudiante+Adam ≈ 2×) y el profesor también: `klqat_train.py estimate --size 4b --embd-mode scales` da **84 GiB antes de fragmentación a `micro_rows 4`**, es decir, por encima de 80. Ese estimador fue ~2× conservador en el 2B (55 GiB estimados frente a 26,8 medidos), así que el pico real del 4B podría estar en ~40-50 GiB, pero **es una extrapolación, no una medición**: hay que medirlo en la H100 antes de decidir nada. Con micro_rows 8 y 16 el estimador sube a 88 y 95 GiB.
- **Ganancia no garantizada:** con `micro_rows 4` ya hay 8.192 tokens por micro-lote; duplicarlo puede dar un 10-30 %, no 2×. El 11 % de MFU puede venir de otras cosas (STE y recálculo por `grad_ckpt`, núcleos GDN, matrices pequeñas con `hidden 2048`).
- **El coste por token sube ~2,2× aunque no cambie la eficiencia** (42,1 frente a 18,8 GFLOP/token en el estimador): una corrida del 4B equivalente a las 427 pasos del 2B (≈ 5,5-6 €) costaría en torno a 12-13 € a la misma tasa de MFU. Esto es independiente de `micro_rows`.

**Orden propuesto (a 0 € hasta el OK del usuario):** Tanda 0 del 4B con `micro_rows 4` midiendo pico de VRAM y tok/s; solo si sobra margen, un barrido corto de 8 y 16 (unos 3 min de entrenamiento cada uno, misma instancia, sin repetir arranque). Se anotan pico y tok/s medidos y se calibra la tanda con esos números. Nada de esto se enciende sin preflight y sin OK explícito.

## Cambiar `tanda` en Terraform REEMPLAZA proyecto y bucket (2026-12-08)

En `main.tf` el proyecto, el bucket y el IAM se llaman `aiinfra-${var.tanda}-<sufijo>`. Una tanda con otro `tanda` en el mismo state **destruye y recrea** proyecto y bucket (con `force_destroy`, y todo lo que haya dentro). Para el 4B se valoró añadir una variable `out_name` y reutilizar el bucket del 2B; el usuario decidió **no tocar Terraform**: el 2B se cerró antes (`-Destroy -PurgeBucket`, tras comprobar que lo que se quería conservar estaba en HF) y el 4B hace un `-Stage` limpio con `tanda = "klqat4b"`. Regla: **cerrar explícitamente la tanda anterior antes de la siguiente, nunca dejar que Terraform la reemplace por accidente**, y listar el contenido del bucket (`aws s3 ls --recursive`) antes de cerrarlo.

Lo que solo existía en el bucket del 2B y se descartó a propósito: `latent_state_lite.ptstate` (7,1 GiB, estado latente intermedio; el usuario prefiere publicar el resultado en safetensors, no el intermedio) y `pack_best.safetensors` (no usado para el `PQ2_0` publicado).

## Scaleway Object Storage: máximo 1000 partes por subida multiparte (2026-12-08)

`-Stage` del 4B falló con `InvalidArgument ... Part number must be an integer between 1 and 1000` en los dos GGUF de 8,4 GiB: con los 8 MiB por defecto de `aws s3`, 8,4 GiB son 1.076 partes. El fallo llega **al subir la parte 1001** (tras ~8 GiB por fichero), no al empezar: se perdió ≈ 1 h de subida. En el 2B (3,5 GiB, 448 partes) nunca se vio. **Regla:** `chunksize ≥ tamaño/1000`. `run.ps1 -Stage` fija ahora `multipart_chunksize = 64MB` en un fichero de configuración propio (`AWS_CONFIG_FILE`, no se toca `~/.aws/config`; admite hasta ~62 GiB por fichero) y se niega a subir algo mayor. Ya hay un test de contrato.

## Dos familias de modelo, dos states: perfiles y workspaces de terraform (2026-12-08)

El state de terraform es uno por directorio y `tanda` da nombre al proyecto y al bucket (`aiinfra-<tanda>-<hex>`). Preparar la Tanda 0 de Gemma con otra `tanda` mientras el bucket del 4B (15,8 GiB subidos en ~1 h) vivia en ese state habria **reemplazado el bucket del 4B**. Solucion sin tocar ningun `.tf`: cada familia tiene un perfil (`families/<familia>.json`, comentario `# model_family = ...` del tfvars) y, si lo pide, su propio **workspace** (`terraform_workspace`; Gemma: `klqatgemma4`; Qwen: `default`, sin cambios).

Reglas que salieron de ello:
- El workspace se fija SIEMPRE con `TF_WORKSPACE` (lo hace `run.ps1` para todas las ordenes, tambien `default` para Qwen). Nunca `terraform workspace select`: persiste en `.terraform/environment` y desviaria las ordenes de la otra familia. `terraform init` con `TF_WORKSPACE` crea el workspace si no existe.
- `Assert-SameTandaInState` se niega a `-Stage/-Plan/-Up` si el bucket del state activo es de OTRA tanda. Lee el JSON del state (no llama a terraform: con el state real, `terraform show` tardaba mas que el timeout de los tests).
- Un state por workspace: `terraform.tfstate.d/<ws>/terraform.tfstate` (ignorado por git). Verificar tras cualquier cambio de workspace que el state `default` conserva sus recursos.
- Cada familia tiene su bundle (`bundle_<familia>/`) y su preflight (`preflight_ok_<familia>.json`): preparar una no invalida la barrera de `-Up` de la otra. `run.ps1` ademas comprueba que el `bundle_dir` del tfvars sea el de la familia.
- Los tests que lanzan PowerShell deben decodificar con `errors="replace"`: PowerShell escribe sus errores en la codificacion OEM («Carácter») y con `PYTHONUTF8=1` Python no puede decodificarlos (stderr queda en `None`).
- Un `.cache` de construccion dentro del directorio de DATA se subiria al bucket: mantenerlo fuera (`data/klqat_gemma4_cache`).

## Tanda 0 del 4B y de Gemma E2B en la H100 (2026-12-08)

Lanzadas en paralelo (workspaces separados, mismo `fr-par-2`, cuota 2). Gemma: 9 min, las tres sondas (`micro_rows` 2, 4, 8) cupieron; ~44/47/52 GiB reales (`nvidia-smi dmon`), 2.560/2.836/3.018 tok/s, ~0,5 EUR por tarifa x tiempo. 4B: 13 min, **las tres sondas (`micro_rows` 4, 8, 16) dieron OOM en el paso 2**.

Lecciones:
- **El gate del minuto 2 debe alojar el estado de Adam.** El de Qwen (`klqat_train.py`) mide un fwd+bwd sin optimizador: paso con 51-54 GiB y el OOM llego al segundo paso (Adam + activaciones a la vez, ~78 GiB). El de Gemma ya hace un paso con lr=0 sobre estado vacio y lo descarta (`zero_lr_step`); portarlo al de Qwen es pendiente (cambia el bundle_klqat: repetir su preflight).
- Una sonda de 5 pasos solo es informativa si el pico se registra DURANTE los pasos con Adam: `nvidia-smi dmon` lo dio por casualidad; falta registrar `torch.cuda.max_memory_allocated()` en `train_log.jsonl`.
- El estimador analitico acerto el sentido en el 4B (84 GiB a `micro_rows` 4 -> OOM) y fue conservador en Gemma (53/57/64 estimados vs 44/47/52 medidos): sirve para descartar, no para afinar.
- Un fallo parcial (OOM de sondas) NO aborta la tanda y el runner termina con rc=0: leer `train_log.jsonl` de cada sonda (un solo paso = OOM en el segundo) y no solo `exit_code`.

## El estado de entrenamiento (`.ptstate`) NO llegó al bucket: subida truncada por el límite de 1000 partes (2026-12-09)

Al preparar `training_state/` para Hugging Face se comprobó el bucket: ni `state_full_step400.ptstate` (4B, 22,6 GiB) ni `state_full_step300.ptstate` (Gemma, ~21 GiB) existían como objetos. Había dos subidas multiparte SIN completar (`list-multipart-uploads`), con 1000 partes de 8 MiB (7,8 GiB) cada una: el límite de 1000 partes de Scaleway cortó la subida, y la instancia se autodestruyó después. El log del servidor decía `[run] estado guardado: state_full_step400.ptstate (23G)`: era cierto en el disco de la instancia, no en el bucket. **El estado completo (latentes fp32 + Adam) de las dos corridas se perdió**; solo quedaron los `pack_*` (niveles ternarios + escalas), que sí subieron (4 GiB y 1,7 GiB).

Qué falló: la subida desde la instancia está en `user_data.sh.tftpl` (`b2b-s3 sync /opt/train/out/ ...` con `amazon/aws-cli` en contenedor) y usa los 8 MiB por defecto: cualquier fichero de más de ~7,8 GiB no puede subirse. `run.ps1 -Stage` ya tenía el parche (64 MiB, lección del 2026-12-08), pero el camino instancia -> bucket no.

Reglas que salen de ello:
- «Estado guardado» en el log del servidor NO es «estado en el bucket». Antes de `-Destroy` hay que listar el bucket (`aws s3 ls --recursive` **y** `aws s3api list-multipart-uploads`) y comprobar que el objeto existe con el tamaño del log. Una subida multiparte pendiente es una señal de fallo, no de éxito.
- `-Destroy -KeepBucket` conserva lo que haya en el bucket; no convierte en copia de seguridad algo que no llegó.
- Fix recomendado, **NO aplicado** (es infraestructura de pago y no se puede probar sin gastar): en `user_data.sh.tftpl` escribir un fichero de configuración con `[default]` + `s3 =` + `multipart_chunksize = 64MB` y pasar `-e AWS_CONFIG_FILE=...` a los `docker run` del wrapper `b2b-s3`; añadir a `run.ps1 -Fetch` una comprobación que liste `out/<tanda>/` y avise si falta un `state_*.ptstate` anunciado en `run.log` o hay multipartes pendientes.
- Efecto en lo publicado: los repos de HF no pueden prometer una reanudación bit a bit; su `training_state/README.md` lo dice y explica el reinicio en caliente desde el pack.

## Tanda 0 MoE (Gemma 4 26B-A4B, `moe_gemma4_t0`) en la H100 (2026-12-09)

Una H100 en fr-par-2 (stock `scarce` en el momento del `-Up`), 31 min de ejecucion, rc=0 en todas las fases; el servidor se autodestruyo. Subida con los 64 MiB de `aws_config` (arreglo de la leccion anterior): los 67 objetos (32,12 GiB) llegaron y coinciden en tamano con lo descargado.

Lecciones:
- **`rc=0` y "tanda completada" NO validan el resultado.** El PPL del profesor sin podar salio en 9.686 en WikiText-2 (sano: ~15-30) y los planes podados al 75 % puntuaron mejor que el profesor: el forward del 26B en el harness esta roto y la cache del profesor, las KL, el criterio y K37/K24 son invalidos (veredicto REJECT del validador por API). El harness solo se habia probado con un modelo dummy de pesos aleatorios y en CPU/GTX 1050 (`experts_implementation` cae a `eager`; en la H100 es `grouped_mm`). Regla: antes de gastar una tanda de pago, un test de cordura con PESOS REALES (PPL del profesor sano) aunque sea una mini-tanda de pocos minutos; y que la tanda aborte (o avise en rc != 0) si la PPL del profesor supera un umbral.
- **Subidas multiparte duplicadas:** `Verify` fallo con 4 subidas multiparte sin completar de los shards 1-4 de K37 (iniciadas 19:40:17Z, el mismo minuto que se completaron los objetos): una carrera entre dos subidas del mismo fichero al terminar la instancia. Los objetos estaban completos (tamano + cabecera safetensors + 657 tensores = indice, K37 y K24); se abortaron las subidas colgadas y `Verify` paso. No usar `-Destroy` si `Verify` falla; comprobar integridad y abortar solo los multipart pendientes.
- La descarga local de 32 GiB tardo ~2 h (~5 MiB/s): para tandas futuras descargar solo lo necesario (`-Fetch` sin `-All`, o solo K elegido) y planificar el disco local.
- **Cierre definitivo de `moe_gemma4` (2026-12-10):** verificados `67` objetos (`32,12 GiB`), destruido cómputo (`0/0/0`), y evaluado `K37 Q4_0` en `llama.cpp b13098` CPU (`wiki` PPL `26.226,50 ± 2.241,52`, `mix` PPL `14.485,31 ± 1.624,06`, más `31.486,18` en 4 chunks). El usuario decidió abandonar el experimento sin lanzar `moe_gemma4_diag` ni Tanda 1 ([`b3_8_gemma4_26b_moe_prune/README.md`](../../b3_8_gemma4_26b_moe_prune/README.md)).

## Tanda 0 de power-retention-sm61 (`prt0`): `pip` rechazado por PEP 668 (2026-12-13)

Una H100 PCIe en fr-par-2 (stock `scarce`). Proyecto aparte, `D:\APPS\power-retention-sm61`, con infraestructura copiada de esta carpeta. Imagen `pytorch/pytorch@sha256:976e46…`: Python 3.12.3 del sistema, torch 2.14.1+cu126.

Qué pasó:
- La instancia arrancó en 27 s, bajó las entradas en 44 s y la imagen en 155 s.
- En el segundo 168, el primer `pip install` falló con `error: externally-managed-environment`.
- `run_tanda.sh` escribió `final.json` (`rule=error`, `reason=pip`) y el servidor se autodestruyó.
- Coste aproximado: ~0,2 EUR (unos 4 min de H100).

Causa: el runner nuevo no copió `export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1`, que todos los `run_*.sh` de esta carpeta llevan para esta imagen.

Lecciones:
- **Al crear un runner nuevo para una imagen ya usada, copia su bloque de `export` entero.** El preflight de power-retention ahora comprueba que esos exports están en `run_tanda.sh`.
- **`pip` no puede tocar la torch ni la triton de la imagen.** Se instalan con `-c constraints.txt` (`torch==<la de la imagen>`, `triton==<la de la imagen>`). Así fallan pronto en lugar de reemplazarlas.
- **Instalación en dos pasos.** Primero el núcleo, que es fatal si falla. Después `lm-eval` aparte, que no es fatal. El log completo va a `out/pip.log`.
- **`run.ps1 -Destroy` en PowerShell 5.1:** los `-target` con clave `for_each` (`scaleway_object.input["…"]`) pierden las comillas al pasarlos a `terraform.exe`, y la destrucción falla con `Invalid target`.
  - Arreglo: los `scaleway_object.*` no son cómputo y se excluyen de los targets; caen con el bucket.
  - La destrucción se repitió al momento. Verificado: state vacío, ningún `train-*` vivo, proyecto y bucket borrados.

## Modal (B3.5, desde 2026-12-16)

Por los problemas de stock de Scaleway, los pasos de pago de la escalera B3.5 pasan a Modal, con el crédito Starter de 30 $/mes
(infraestructura en [`infra/modal-train/`](../modal-train/README.md), regla 10 de AGENTS.md §5). Las lecciones de esta página siguen valiendo:

| Lección de Scaleway | Equivalente en Modal |
| :-- | :-- |
| Preflight y Gate 0 antes de pagar | `preflight_modal.py`; `modal_app.py` se niega sin `preflight_ok.json` |
| `python` es el de Conda en la imagen de PyTorch (incidente 5) | Los jobs invocan `python`; `stdout+stderr` siempre a `/vol/jobs/<job>/worker.log` |
| `USE_HUB_KERNELS=NO` (incidente 1) | Fijado en la imagen de `modal_app.py` |
| Guardar el estado siempre (`KEEP_STATE`) | Las GPU de Modal son interrumpibles: checkpoint en el Volume, `commit` cada 5 min, `retries` y prueba local de reanudación |
| Auto-apagado y destrucción verificada | `timeout` por job y contenedores efímeros; verificar en el panel 0 contenedores activos y anotar `actual_usd` en `ledger.jsonl` |

Incidentes de Modal: ninguno todavía (no se ha lanzado nada).

### Incidente M0 (Modal, 2026-12-16): la imagen no se construye por PEP 668

- Primer `modal run --job m0_smoke`: la capa base se copió bien, pero `pip_install_from_requirements` falló con
  `externally-managed-environment` (Python 3.12 del sistema en `pytorch/pytorch@sha256:1262abc8…`). No llegó a arrancar ninguna GPU;
  solo hubo CPU de build de imagen.
- Causa: la misma de `prt0`. `modal_app.py` no copió los exports `PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
  PIP_DISABLE_PIP_VERSION_CHECK=1` ni el `constraints.txt` de torch/triton.
- Arreglo: `.env(...)` con esos exports antes de instalar y `-c /constraints.txt` (`torch==2.14.1`, `triton==3.8.0`).
- Lección: la tabla de equivalencias de arriba vale también para la imagen de Modal; el preflight no construye la imagen, así que un
  error de build solo aparece al lanzar.

### Incidente M0 bis (Modal, 2026-12-16): el contenedor no arranca (`IndexError` en `HERE.parents[1]`)

- Segundo lanzamiento: imagen construida, pero el contenedor `run_l4` fallaba al importar `modal_app.py`. Modal lo copia a
  `/root/modal_app.py`, y `Path(__file__).parent.parents[1]` no existe ahí. Modal reintentaba el arranque en bucle; se paró la app.
- Coste: arranques fallidos de L4 de segundos (anotar el importe real del panel en `ledger.jsonl`).
- Arreglo: `REPO` solo apunta al repo si existe `b3_5_qwen4_ladder/` dos niveles arriba; si no, `/bundle`. Test nuevo
  `TestContainerImport` que importa `modal_app.py` desde un directorio sin repo; el preflight lo ejecuta en el paso 3.
- Lección: todo el código a nivel de módulo de `modal_app.py` se ejecuta también dentro del contenedor.

### S0-probe (Modal, 2026-12-16): cinco fallos antes de medir

| # | Síntoma | Causa | Arreglo |
| :-- | :-- | :-- | :-- |
| 1 | `ConflictError`: Modal no determina la versión de Python | Las imágenes de vLLM/SGLang solo traen `python3` | `RUN ln -sf $(command -v python3) /usr/local/bin/python` |
| 2 | `ImageBuildError ... external shut-down` | `modal run` construía también la imagen de SGLang (decenas de GB) al lanzar vLLM | Runner de motor solo si `LADDER_ENGINE` lo pide |
| 3 | vLLM: `model type qwen4_moe_text` no reconocido | La cirugía exporta `Qwen4MoeForCausalLM`; el formato oficial es `qwen4_moe` / `ConditionalGeneration` con `model.language_model.*` | `export_served` a `/vol/served/` con la config oficial |
| 4 | vLLM: falta `preprocessor_config.json` | La clase oficial carga el procesador aunque `language_model_only=true` | Copiar los ficheros del procesador del repo oficial |
| 5 | SGLang: `MLIRError` en FlashAttention CuTe al capturar el CUDA graph de decode | Ese backend no compila en L40S/sm_89 con Qwen4 | `--attention-backend triton` |

Además, el monitor solo leía el log de `modal run`, que daba `rc=0` aunque el motor muriera: ahora `watch_job.sh` lee los logs del
motor en el Volume y `s0_probe.py` sale con `rc!=0`. Con `rc!=0`, los `retries` del runner relanzaron la sonda rota: los runners de
motor pasan a `retries=0`.

## Modal · b4_ctl_4b (2026-12-21): `llama-perplexity` de la imagen oficial no arranca (rc=127)

- **Qué pasó:** el job midió 95 s en L4 y se detuvo en el primer modelo: `error while loading shared libraries: libllama-perplexity-impl.so`. La imagen `ghcr.io/ggml-org/llama.cpp:full-cuda` no define `LD_LIBRARY_PATH` y el binario enlaza `libllama*.so`. Sin descargas útiles perdidas; gasto real en el panel pendiente de anotar (órdenes de céntimos).
- **Causa raíz mía:** lancé sin haber ejecutado ni una vez el binario de la imagen. El preflight gratuito no cubre "el binario arranca en la imagen".
- **Corrección:** `lib_env()` añade al `LD_LIBRARY_PATH` los directorios con `libllama*.so`, y `--version` se ejecuta antes de bajar nada y detiene el job si falla.
- **Regla:** antes de un `modal run` con una imagen de terceros, comprobar que el ejecutable arranca (a ser posible en local o en CPU de bajo coste); no suponer que la imagen oficial trae su entorno listo.

## Modal · b5_prelude_probe (2026-12-21): la prueba previa encontró un defecto del tokenizador (sin gasto relevante)

- **Qué pasó:** la prueba sin pesos (L4, ~3 min) arrancó todas las herramientas y comparó 301 741 ids de `wiki.test.raw` entre `llama-tokenize` y HF: **un solo id distinto, el primero** (HF `▁` 261367; llama.cpp `▁▁` 369). El job terminó con `rc=1` por diseño (puerta de paridad).
- **Causa:** `prelude-base` usa `LlamaTokenizer` con `prepend_scheme: never`. `convert_hf_to_gguf.py` no escribe `tokenizer.ggml.add_space_prefix` y llama.cpp usa su valor por defecto (verdadero): añade un prefijo de espacio ficticio que el modelo no vio en entrenamiento. Afecta al primer token de cada texto.
- **Corrección:** envoltorio del conversor que fija `add_space_prefix=false` (como ya hace el conversor con Gemma), probado en local con el conversor ca123ba (clave presente y `False`). Se mide la paridad con el conversor normal y con el envoltorio.
- **Falsos negativos de mi script:** `llama-quantize` no admite `--version` (sale con 1 e imprime su ayuda); ya no cuenta como fallo.
- **Dato para el siguiente paso:** el contenedor de llama.cpp ve `nproc=1`; para convertir y cuantizar un 9B hay que fijar `cpu=` en el runner.
- **Regla:** una puerta de paridad sin pesos es barata (céntimos) y detecta fallos que invalidarían toda la REF; hacerla siempre antes de S1.

## Modal · b5_prelude_s1a (2026-12-21): el control cruzado de HF falla por `accelerate` (conversion y REF intactas)

- **Qué pasó:** S1a descargó (225 s), convirtio a BF16 (399 tensores, `add_space_prefix=false`, guardado en `/vol/prelude`) y fallo en el control cruzado: `AutoModelForCausalLM.from_pretrained(..., device_map="cuda")` exige `accelerate`, que la imagen no trae. `torch` CUDA si se instalo.
- **Causa raiz mia:** probe solo comprobo que `transformers` estaba; no ejecute la carga de un modelo con las opciones que iba a usar. El selftest de `b5_hf_ppl.py` es solo numerico.
- **Correccion:** cargar en CPU y `.to("cuda")`, sin `device_map`. El job reanuda desde `state.json` (conversion hecha) y vuelve a descargar solo el safetensors.
- **Regla:** una dependencia opcional de una libreria (`device_map` -> `accelerate`) no aparece en `import transformers`; probar la ruta de codigo exacta con un modelo diminuto antes de gastar, o evitar la opcion.

## Modal · b5_prelude_s1b (2026-12-21): 13 mediciones invalidas por un aviso que llama.cpp no convierte en error (~0,3 $)

- **Qué pasó:** las 13 cuantizaciones de mradermacher dieron KLD ~19-22 y PPL de 1e9-1e10. El log de cada una decia `kl_divergence: inconsistent vocabulary (262145 vs 262272)`; llama.cpp solo avisa y sigue leyendo el `base.kld` con el vocabulario equivocado, asi que los logits quedan desalineados. Ademas son otro checkpoint (pesos de noviembre, post-anneal), no el base actual.
- **Mi error:** diagnostique mal en voz alta (culpe al RoPE de su metadata) y lei mal dos columnas pegadas (PPL 124 595 en lugar de 1,1e9). Lo corrigio un agente de solo lectura; lo verifique en los logs guardados. No habia leido el log antes de teorizar.
- **Correccion:** `vocab_inconsistent()` invalida cualquier medicion cuyo log lo contenga; las RC se descartan antes de medir si el vocabulario de su GGUF no es el de la REF (se lee de la cabecera).
- **Regla:** un aviso (`W`/`E` sin abortar) de la herramienta de medida es un fallo de la medicion, y se busca en los logs antes de interpretar numeros absurdos; los numeros absurdos se leen del JSON, no de una tabla con columnas pegadas.

## Modal · b5_prelude_s1b (2026-12-21): borré cuatro cuantizaciones que el usuario había dicho que se publicarían (~0,3 $ de recrearlas)

- **Qué pasó:** `s1b()` cuantizaba Q2_K/Q3_K_M/Q4_0/Q4_K_M desde el BF16, las medía y las borraba (`path.unlink` en el `finally`) para ahorrar disco. El usuario había dicho de forma explícita que se publicarían **todas** las cuantizaciones, propias y no oficiales, en una sola ficha. Al llegar a publicar faltaban esas cuatro y hubo que recrearlas con un job de pago extra.
- **Causa:** apliqué por inercia «borra lo medido» (válido para modelos de terceros que se descargan) a artefactos propios que forman parte del entregable. No cruzé el diseño del job con lo que el usuario ya había decidido.
- **Regla:** todo artefacto generado por nosotros que el usuario haya dicho que se publica (o que haya llamado «interesante») se **persiste en el Volume** al generarse y se borra solo al final del experimento, tras publicarlo o con su OK. Solo se borran sin preguntar los ficheros de terceros descargados para medir. Antes de escribir un `unlink` en un job de pago, repasar qué entregables prometió el usuario.
