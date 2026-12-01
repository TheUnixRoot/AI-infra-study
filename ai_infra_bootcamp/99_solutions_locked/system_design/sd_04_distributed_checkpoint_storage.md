# SD-04 · Referencia: pipeline de almacenamiento para checkpoints

🔒 Ábrela solo después de tu sesión de 60 min con el [cuaderno](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_04_distributed_checkpoint_storage/).
Datos del enunciado: *ilustrativos*. Base: [guía 04, micro-lectura 5](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/)
(16 B/parámetro, Lustre/S3, DCP, Young), [guía 02](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl/) (ZeRO/FSDP) y
[guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/) (PCIe, NDR, límites de S3, Llama 3).

---

## 1. Requisitos y SLOs

**Funcionales**: guardar el estado completo (pesos, optimizador, *data loader*, RNG) cada 30 min; niveles RAM → NVMe → FS
paralelo → object storage; commit atómico (un checkpoint es válido entero o no existe); restauración con la misma u otra
topología; retención con hitos; varios jobs compartiendo almacenamiento. **Fuera**: carga de datasets, scheduler.

| SLI | Objetivo (*ilustrativo*) | Ventana |
| :--- | :--- | :--- |
| Parada de GPU por checkpoints | < 1 % del tiempo | por job, diaria |
| Trabajo perdido por caída de nodos | ≤ 1 h (objetivo real ≤ 30 min) | por evento |
| Último checkpoint en FS (RPO de nivel 2) | ≤ 30 min + subida | continuo |
| Reanudación con nodos sanos | < 10 min | por evento |
| Hitos sobreviven a la pérdida del FS | 100 %, 90 días | — |

**Qué domina el diseño**: no el ancho de banda medio (es pequeño), sino **las ráfagas** (todos los ranks y jobs escriben a la
vez) y la **consistencia** (miles de ficheros que deben formar un checkpoint válido o ninguno). Llama 3 reporta exactamente
el problema de las ráfagas de escritura sobre un almacenamiento de 2 TB/s sostenidos y 7 TB/s pico (guía 06).

---

## 2. Cuentas de servilleta

```text
 estado 70B  = 16 B x 70e9 = 1,12 TB   (sin gradientes: 14 B
               -> 0,98 TB; mismo orden)
 por GPU     = 1,12 TB / 2.048 ~ 547 MB ; por nodo ~ 4,4 GB
 405B        = 6,48 TB -> 3,2 GB por GPU ; 25 GB por nodo
 (Llama 3: de 1 MB a 4 GB por GPU -> estamos en rango)

 (1) GPU -> RAM: PCIe Gen5 x16 ~64 GB/s por sentido
     547 MB -> ~10 ms de bus; la parada real (sincronizar
     ranks, staging) ~ segundos -> C ~ 5 s (guía 04)
 (2) RAM -> NVMe a 10 GB/s: 4,4 GB -> 0,44 s (405B: 2,5 s)
 (3) nodo -> FS: red 2 x 200 Gb/s = 50 GB/s por nodo
     256 nodos a la vez = 12,8 TB/s de demanda
     FS = 200 GB/s -> 64x sobresuscrito: RÁFAGA
     1,12 TB a 200 GB/s = 5,6 s si el job tiene todo el FS
     5 jobs a la vez a 40 GB/s c/u -> 28 s por job
```

**¿Cuánto cuesta hacerlo síncrono?** (*ilustrativo*): parada ≈ 28 s de subida + coordinación ≈ 30 s por checkpoint; 48 al día
= 24 min/día = **1,7 %** del tiempo (incumple el 1 %) ≈ 819 GPU-h/día ≈ 3.700 USD/día a 4,50 USD/GPU-h (lista, guía 06).
Asíncrono con $C \approx 5$ s: 4 min/día = **0,28 %** ≈ 137 GPU-h ≈ 610 USD/día.

**Intervalo** (tasa de Llama 3 extrapolada linealmente, *ilustrativa*: $1{,}97\times10^{-5}$ fallos por GPU-h):

```text
 MTBF job 2.048 GPU = 1 / (1,97e-5 x 2.048) ~ 24,8 h
 Young tau = sqrt(2 C M), M = 89.300 s
   C = 5 s  -> ~945 s   ~ 16 min
   C = 60 s -> ~3.270 s ~ 55 min
 trabajo perdido por fallo ~ tau/2 + reanudación
   30 min: 15 + 10 = 25 min x 2.048 GPU ~ 850 GPU-h
           ~ 3.800 USD por fallo, ~1 fallo/día
```

Con async, 30 min es conservador: bajar a ~15 min reduce el trabajo perdido a la mitad por ~0,3 % más de parada.

**Object storage** ([S3 performance](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html);
[límites de multipart](https://docs.aws.amazon.com/AmazonS3/latest/userguide/qfacts.html)):

```text
 partes de 64 MiB (*ilustr.*): 1,12 TB / 64 MiB ~ 16.700 PUT
   en 10 min -> ~28 PUT/s (holgado)
   en una ráfaga de 5 s -> ~3.300 PUT/s ~ límite de
   3.500 PUT/s POR PREFIJO -> un prefijo por rank
 multipart: 10.000 partes, 5 MiB-5 GiB por parte,
   objeto máx. 48,8 TiB; recomendado desde ~100 MB
```

**Retención** (*ilustrativo*): hitos cada 6 h × 90 días = 360. Completos: 360 × 1,12 TB ≈ **403 TB** (405B: ≈2,3 PB). Política
mejor: estado completo solo para los hitos de los últimos 7 días (28 × 1,12 ≈ 31 TB) y **solo pesos BF16** (2 B/parámetro =
140 GB) para el resto (332 × 0,14 ≈ 46 TB): **≈ 78 TB**. El optimizador solo sirve para reanudar; para evaluar basta con pesos.

---

## 3. API

```text
 handle = ckpt.save(step, state)      # DCP async_save
   bloquea solo el staging a RAM; handle.local_done()
 manifest.json (uno por checkpoint, se escribe el ÚLTIMO)
   run_id, step, world_size, mesh {dp, tp, pp, fsdp}
   shards[]: path, bytes, crc32c, rank
   dcp_metadata: ruta del .metadata global
   dataloader_state, rng, code_version, created_at
   tiers: {nvme: ok, fs: ok, object: pending}
 latest -> step-000123 (puntero; commit = actualizarlo)
 ckpt.restore(run_id, step|latest, new_mesh) -> state
 RetentionPolicy: keepLastFS=4, milestoneEvery=6h,
   milestoneFullFor=7d, then=weightsOnly, ttl=90d
```

Layout de claves (*ilustrativo*): `runs/<run>/step-<n>/rank-<r>/...` en object storage: el rank va pronto en la ruta para que
cada rank escriba bajo su propio prefijo.

---

## 4. Arquitectura

```text
 GPU HBM
   | (1) copia D2H por PCIe       <- único bloqueo
   v
 RAM del host: staging de DCP (doble buffer)
   | (2) hilo/proceso de fondo (async_save)
   v
 NVMe local (FileSystemWriter)  --(2b)--> réplica en
   |                                      nodo par (opc.)
   | (3) agente de subida por nodo (proceso aparte):
   |     token bucket por job, CRC, reintentos
   v
 FS paralelo (tipo Lustre): últimos 4 -> reanudar rápido
   | (4) cada 6 h (hito), asíncrono
   v
 object storage (S3): hitos 90 días, prefijo por rank
 catálogo: manifest + puntero 'latest' (commit atómico)
 restore: FS/objeto -> NVMe de nodos nuevos -> broadcast
```

| Componente | Responsabilidad | Tecnología |
| :--- | :--- | :--- |
| Escritor en el job | estado por rank, staging, metadata global | PyTorch DCP `async_save` + `FileSystemWriter` |
| Agente de subida | NVMe → FS → objeto, sin bloquear | daemon por nodo con worker pool y backpressure |
| QoS de almacenamiento | repartir el FS entre jobs | presupuesto por job (token bucket central) |
| Catálogo | manifests, punteros, estado por nivel | base de datos pequeña + manifest en el propio almacén |
| GC / retención | aplicar política, nunca borrar el último válido | job periódico |
| Restore | prefetch y re-sharding | DCP load + broadcast por IB |

**PyTorch DCP** ([doc](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)): cada rank guarda **solo sus
shards locales**; `async_save` copia primero el `state_dict` al *staging* (memoria de CPU por defecto) y llama a `save` en un
hilo aparte (o en un proceso, con `async_checkpointer_type`), devolviendo un *future*; `FileSystemWriter` escribe un fichero
por petición de escritura más un fichero global `.metadata` si hay coordinación de ranks; el `finish()` del coordinador
"escribe los metadatos y marca el checkpoint como correcto"; al cargar, DCP **re-particiona** a otra topología.

---

## 5. Deep dives

### 5.1 Escritura por niveles sin parar la GPU

- La GPU solo espera a (1). (2) lo hace DCP en segundo plano; (3) y (4), un **proceso de nodo** independiente del
  entrenamiento: si el trainer muere, la subida sigue.
- **Doble buffer** en RAM: 2 × 4,4 GB por nodo (2 × 25 GB con 405B) frente a ~2 TB: trivial. Regla: no lanzar el checkpoint
  $n+1$ si el $n$ no ha llegado a NVMe; si el FS va lento, el agente **descarta el pendiente más viejo** (*coalescing*), no
  acumula una cola sin límite (backpressure, p31).
- **Ráfagas**: cada job tiene un presupuesto de ancho de banda del FS (token bucket, p26) y un **desfase** de inicio
  (*jitter*) para que 5 jobs no escriban todos en los minutos :00 y :30. Con 40 GB/s por job, 28 s de subida en una ventana
  de 30 min.
- **Lustre**: ficheros grandes con *striping* sobre varios OST y, sobre todo, **pocos ficheros por rank**: el cuello en
  checkpoints con miles de ranks suele ser el servidor de metadatos, no los OST ([Lustre](https://wiki.lustre.org/Introduction_to_Lustre), guía 04).

### 5.2 Consistencia: ¿cuándo es válido un checkpoint?

```text
 step-123/rank-*/shards   (cada rank, con CRC)
        \  todos OK
         v
 .metadata global (finish() del coordinador DCP)
         v
 manifest.json (agente: lista, tamaños, CRC, niveles)
         v
 puntero latest -> step-123        = COMMIT
```

- Es un pequeño **DAG** (p34): el puntero solo avanza cuando todos los nodos anteriores están completos. Un checkpoint sin
  manifest es basura que el GC limpia.
- **FS POSIX**: escribir `latest.tmp` y `rename` (atómico en el mismo sistema de ficheros). **S3**: un PUT de objeto es atómico
  y S3 ofrece consistencia fuerte *read-after-write* en GET, PUT y LIST ([S3 consistency](https://aws.amazon.com/s3/consistency/)):
  el lector que ve el puntero nuevo ve el manifest.
- **Validación**: un *scrubber* relee los CRC tras la subida; antes del commit, el job comprueba que la pérdida no es NaN ni
  tiene un pico anómalo (*ilustrativo*): un CRC correcto no protege de corrupción silenciosa **antes** de escribir.
- **Corrupto descubierto 2 días después**: por eso se conservan varios checkpoints validados y el GC nunca borra el último hito
  validado; se reanuda desde el anterior y se investiga (¿GPU con errores de memoria? → SD-03).

### 5.3 Restauración rápida y re-sharding

- **Mismos nodos** (fallo de proceso): leer de NVMe local; segundos.
- **Nodo perdido**: los nuevos nodos leen del FS (1,12 TB a 40–200 GB/s ≈ 6–28 s) o del nodo par si hay réplica (2b).
- **Evitar la tormenta de lecturas**: con FSDP/HSDP, los ranks que guardan el **mismo** shard en distintas réplicas DP no
  leen todos del FS: lee uno y lo **difunde** por la red de cómputo (NDR 50 GB/s por GPU, guía 06), que no compite con la
  red de almacenamiento.
- **Otra topología** (2.048 → 1.536 GPUs): DCP re-particiona al cargar; el manifest guarda el `mesh` original y el *data
  loader* se reposiciona por `step`/muestras vistas para no repetir ni saltar datos.
- **Presupuesto de 10 min** (*ilustrativo*): detección y reprogramación 3–5 min (SD-02/SD-03), arranque de contenedores 1–2 min,
  carga < 1 min, *warm-up* y primeros pasos. Prefetch al NVMe de los nodos de repuesto mientras se reprograma.

### 5.4 Durabilidad por niveles

| Nivel | Sobrevive a | Para qué |
| :--- | :--- | :--- |
| RAM del host | caída del proceso de Python | staging |
| NVMe local | reinicio del contenedor | reanudar en segundos |
| Nodo par (opcional) | pérdida de un nodo | reanudar sin el FS |
| FS paralelo | pérdida de nodos | últimos 4 checkpoints |
| Object storage | pérdida del FS | hitos 90 días |

---

## 6. Fallos

| Fallo | Detección | Mitigación |
| :--- | :--- | :--- |
| FS al 30 % en mitad del checkpoint | latencia y *upload lag* del agente | la GPU no lo nota; coalescing; alerta si el RPO de FS > 1 h |
| Nodo cae antes de subir sus shards | manifest incompleto | reanudar del último commit (≤ 30 min); réplica par si se exige menos |
| 5 jobs en :00 y :30 | picos de cola en el FS | desfase por job + presupuesto de ancho de banda |
| S3 503 *Slow Down* | errores 503 por prefijo | prefijo por rank, backoff exponencial con jitter (p35) |
| Tormenta de metadatos en Lustre | latencia del MDS | menos ficheros por rank, directorios por step, sin `ls` masivos |
| Checkpoint corrupto (2 días) | scrubber, fallo al cargar | conservar N validados; investigar hardware (SD-03) |
| OOM del host por staging | RAM del nodo | presupuesto de doble buffer; no solapar checkpoints |
| Código distinto al restaurar | `code_version` del manifest | bloquear o migrar explícitamente |
| GC borra lo que no debe | auditoría, *soft delete* | política como código; nunca el último hito validado |

---

## 7. Trade-offs

| Decisión | Alternativa descartada | Por qué |
| :--- | :--- | :--- |
| Async por niveles | síncrono al FS | 1,7 % frente a 0,28 % de parada (sección 2) |
| FS paralelo como nivel caliente | solo object storage | latencia y ráfagas de PUT; el FS reanuda en segundos |
| Object storage para hitos | solo FS | durabilidad ante la pérdida del FS y coste por TB |
| Un prefijo/directorio por rank | todo bajo un prefijo | límite de 3.500 PUT/s por prefijo; metadatos |
| Hitos antiguos solo con pesos | estado completo 90 días | 78 TB frente a 403 TB |
| Réplica en nodo par opcional | obligatoria | RAM/red extra; el FS ya cumple ≤ 1 h |
| 30 min (o 15) de intervalo | Young con $C$ síncrono (55 min) | con async el óptimo baja a ~16 min |

---

## 8. Métricas y alertas

- **Por job**: parada por checkpoint (p50/p99) y % del tiempo; *upload lag* por nivel (edad del último checkpoint en FS y en
  objeto = RPO real); duración de restore; checkpoints fallidos o sin commit.
- **Almacenamiento**: ancho de banda por job frente a presupuesto, latencia del MDS, 503 de S3 por prefijo, capacidad por
  política de retención.
- **Alertas**: RPO de FS > 1 h (incumple el requisito); scrubber con CRC incorrecto (página); parada > 1 % en el día;
  checkpoints sin commit consecutivos.

---

## 9. Coste (*ilustrativo*)

- **GPU**: la partida grande. Síncrono ≈ 3.700 USD/día de parada frente a ≈ 610 USD/día async; cada fallo ≈ 3.800 USD de
  trabajo perdido a 30 min de intervalo (≈ la mitad con 15 min).
- **Almacenamiento**: capacidad × precio por GB-mes de tu proveedor (no fijado aquí: consúltalo con fecha). La política de
  retención cambia el término de capacidad ×5 (403 frente a 78 TB).
- **Red**: la de almacenamiento separada de la de cómputo evita que la subida frene las colectivas.

---

## 10. Evolución

- **405B (6,48 TB) con el mismo intervalo**: staging 25 GB por nodo (sigue siendo trivial), subida ≈ 162 s a 40 GB/s, hitos
  completos ≈ 2,3 PB en 90 días → la política de "solo pesos" (810 GB por hito) pasa a ser obligatoria.
- **×10 jobs**: QoS de almacenamiento como servicio (reservas de ancho de banda por job) y nivel de objeto con caché cercana.
- **Multi-región**: replicación asíncrona de hitos para recuperación ante desastre; nunca en el camino del checkpoint.

---

## 11. Qué diferencia a un candidato Senior aquí

- Ve que el ancho de banda **medio** es pequeño y que el problema son las **ráfagas** y la **consistencia**.
- Cuantifica la parada síncrona frente a la asíncrona y la conecta con Young y con USD por fallo.
- Diseña un **protocolo de commit** explícito (shards → metadata → manifest → puntero) y sabe qué garantías de atomicidad da
  cada almacén (`rename` POSIX, PUT y consistencia fuerte de S3).
- Evita la tormenta de lecturas en el restore con broadcast y usa el re-sharding de DCP para cambiar de topología.
- Separa "reanudar" (optimizador) de "evaluar" (pesos) para que la retención no cueste PB.

**Conexión con lo practicado**: [lab Slurm, ejercicio 5](../../../b5_5_slurm_lab/LAB_SLURM.md) (fallo de nodo y reanudación
desde checkpoint atómico con `train_ckpt.py`), p26 (token bucket de ancho de banda), p31 (agente con backpressure), p34 (DAG
del commit), p35 (reintentos con jitter frente a 503).
