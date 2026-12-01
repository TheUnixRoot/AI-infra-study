# SD-01 · Referencia: plataforma de inferencia LLM multi-tenant

🔒 Ábrela solo después de tu sesión de 60 min con el [cuaderno](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_01_multitenant_llm_serving/).
Datos del enunciado: *ilustrativos* (los da el entrevistador). Cifras de hardware y modelos: [guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/)
y [guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/).

---

## 1. Requisitos y SLOs (lo que deberías haber cerrado en 8 min)

**Funcionales**: API compatible con OpenAI (chat completions con streaming), catálogo de modelos (8B y 70B), tiers *free*,
*pay-as-you-go* y *enterprise* con capacidad reservada, límites por tenant en TPM y RPM, medición de tokens para facturar.
**Fuera de alcance**: fine-tuning, entrenamiento, moderación.

| SLI (tiers de pago) | Objetivo | Ventana |
| :--- | :--- | :--- |
| TTFT p99 8B / 70B | ≤ 1 s / ≤ 2 s | 30 días |
| TPOT p99 8B / 70B | ≤ 50 / ≤ 80 ms | 30 días |
| Disponibilidad (respuestas no 5xx) | 99,9 % | 30 días |
| Free | best effort, se descarta primero | — |

**Qué domina el diseño**: la **memoria de KV-cache y la cola por réplica**, no los FLOPs. La concurrencia que cabe en cada
réplica dentro del SLO fija el número de GPUs; el prefix caching y el enrutado deciden cuánto rinde cada GPU.

---

## 2. Cuentas de servilleta

Supuestos del enunciado (*ilustrativos*): 1.000 req/s pico (800 al 8B, 200 al 70B), 2.000 tokens de entrada y 250 de salida,
60 % de prefijo repetido, benchmark de 64 concurrentes por H100 (8B) y 96 por réplica TP=4 (70B).

```text
 tokens/s     = 1.000 x (2.000 + 250) = 2,25 M tok/s
   entrada    = 2,0 M tok/s ; salida = 250 k tok/s

 8B  W (al límite del SLO) = 1 + 249 x 0,050 = 13,45 s
     L = 800 x 13,45       = 10.760 en vuelo
     réplicas = 10.760 / (64 x 0,7) = 241 (1 H100 c/u)
 70B W = 2 + 249 x 0,080   = 21,9 s
     L = 200 x 21,9        = 4.384 en vuelo
     réplicas = 4.384 / (96 x 0,7)  = 66 (x4 = 264 H100)

 total ~ 505 H100 (+5 % fallos y despliegues) ~ 530
```

Método de la [guía 01, micro-lectura 5](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/): Little $L=\lambda W$ con
$W$ pesimista (al límite del SLO), objetivo de ocupación 70 % y margen por fallos.

**Comprobación de KV** (¿cabe la concurrencia del benchmark?):

- 8B: 128 KiB/token × 2.250 tokens ≈ 281 MiB por secuencia; 64 secuencias ≈ 17,6 GiB, dentro de los ≈51 GB libres de una
  H100 tras pesos y *overheads* (supuestos de la guía 01). **No** limita la KV: limita el SLO.
- 70B: 320 KiB/token × 2.250 ≈ 703 MiB por secuencia; 96 secuencias ≈ 66 GiB, dentro de los ≈128 GB de KV de una réplica
  TP=4 (guía 01). Una sola secuencia de 32K ya son 10 GiB: los prompts largos van a un pool aparte (sección 5).

**Comprobación por la física** (segundo camino, *ilustrativo*):

```text
 prefill 8B  = 800 x 2.000 tok x 2 x 8e9 FLOP = 2,6e16 FLOP/s
   a ~495 TFLOPS efectivos (50 % MFU)         -> ~52 H100
   con 60 % de prefijo cacheado (0,64 M tok/s)-> ~21 H100
 decode 8B, batch 64: lee 16 GB pesos + ~18 GiB KV por paso
   ~10 ms/paso a 3,35 TB/s -> techo ~6.000 tok/s por H100
   200 k tok/s de salida / 6.000               -> ~33 H100
```

La física dice ~55–85 H100 para el 8B y el plan por benchmark dice 241. **Esa brecha es el hallazgo**: el "64 concurrentes" se
midió sin prefijos compartidos y con un $W$ pesimista. Prioridad 1 de la v1: re-medir con la distribución real y prefijos
compartidos (lo que hace `run_load_suite.py` del [kit vLLM](../../../b2_2_vllm_vs_sglang/README.md)) antes de comprar GPUs.

**Arranque en frío** (guía 06): 140 GB de pesos del 70B a 2 GB/s = 70 s solo de lectura; desde NVMe local a ~10 GB/s
(*ilustrativo*) ≈ 14 s. El 8B (16 GB) tarda ~8 s a 2 GB/s.

---

## 3. API

```text
 POST /v1/chat/completions
   model, messages[], max_tokens, stream, temperature, user
   -> 200 SSE: delta...; último evento: usage
      {prompt_tokens, completion_tokens, cached_tokens}
   -> 400 context_length_exceeded (prompt + max_tokens > límite)
   -> 429 rate_limited  (Retry-After; límite restante en cabeceras)
   -> 503 overloaded    (Retry-After; nunca reintentar en bucle)
 GET  /v1/models                 catálogo visible para el tenant
```

Plano de control (CRDs o API interna):

```text
 TenantPolicy  tenant, tier, tpm, rpm, maxInflightTokens,
               models[], reservedPool?, cacheSalt
 ModelPool     model, dtype, tp, minReplicas, maxReplicas,
               targetConcurrency, maxModelLen,
               mode: colocated | disaggregated
               {prefillReplicas, decodeReplicas, kvConnector}
 status        readyReplicas, queueDepth, ttftP99, kvUsage
```

`maxInflightTokens` (prompt + `max_tokens` de las peticiones en vuelo) protege la KV-cache, que TPM no protege: un tenant puede
estar dentro de su TPM y llenar la KV de una réplica con pocas peticiones de 30K.

---

## 4. Arquitectura

```text
 clientes (API compatible OpenAI, streaming SSE)
        |
        v
 +---------------+   +---------------------+
 | API gateway   |-->| rate limiter        | TPM / RPM /
 | authn, tenant |   | buckets por tenant  | inflight tokens
 | tokenizador   |   | (shards por hash)   | (p26, p28)
 +-------+-------+   +---------------------+
         | modelo, tier, tokens estimados
         v
 +-------------------------------+
 | admisión: cola WFQ por modelo | free se descarta primero
 +-------+-----------------------+
         v
 +-------------------------------+   scrape /metrics:
 | router prefix-aware           |<- waiting, kv_usage,
 | hash(salt, prefijo) + carga   |   prefix hits
 +---+------------+-----------+--+
     |            |           |
     v            v           v
 [pool 8B]   [pool 70B]   [pool 70B long-ctx]
 vLLM x241   TP=4 x66     prefill | decode
 colocated   colocated    KV por RDMA (NIXL)
     ^            ^           ^
     +------------+-----------+
     | autoscaler (cola, concurrencia)
     | caché de pesos en NVMe + réplicas en espera
 plano de control: catálogo, TenantPolicy, ModelPool
 telemetría -> Prometheus ; usage -> metering -> billing
```

**Plano de datos**: gateway → limitador → admisión → router → réplica vLLM → stream de vuelta. **Plano de control**:
políticas de tenant, pools de modelo, autoscaler, despliegues. **Estado**: buckets por tenant (limitador), colas de admisión
(memoria, reconstruibles), KV-cache (en cada réplica, desechable), uso facturable (log duradero de eventos `usage`).

| Componente | Responsabilidad | Tecnología candidata |
| :--- | :--- | :--- |
| Gateway | authn, tenant, tokenizar, SSE | Envoy + ext-proc o servicio propio |
| Rate limiter | TPM/RPM/inflight por tenant | servicio shardeado, buckets en memoria |
| Admisión | WFQ por tier, *load shedding* | dentro del router |
| Router | elegir réplica: prefijo + carga | Gateway API Inference Extension (EPP) o propio |
| Motor | continuous batching, paged KV, prefix cache | vLLM ([guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/)) |
| Autoscaler | réplicas por cola/concurrencia | HPA con métricas custom/external o controlador propio |
| Metering | contar tokens reales para facturar | eventos `usage` → log duradero |

---

## 5. Deep dives

### 5.1 Enrutado prefix-aware (p28)

- **Clave**: `hash(cacheSalt del tenant, primeros k bloques del prompt)`, con `k` tal que cubra el system prompt típico (p. ej.
  los primeros 512 tokens, *ilustrativo*). vLLM solo cachea **bloques llenos** y encadena el hash del bloque padre
  ([guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/)): dos prompts con el mismo prefijo dan la misma cadena.
- **Anillo de consistent hashing con nodos virtuales** (ejercicio p28): añadir o quitar una réplica solo remapea ≈ $1/N$ de
  las claves, así que un escalado no "enfría" toda la caché.
- **Carga acotada**: una réplica no acepta más de $(1+\varepsilon)$ veces la carga media; si está llena, se pasa a la
  siguiente del anillo ([*Consistent Hashing with Bounded Loads*](https://arxiv.org/abs/1608.01350)). Sin esto, un system
  prompt popular crea un *hot spot*.
- **Señales de carga** desde `/metrics` de cada réplica: `vllm:num_requests_waiting` y `vllm:kv_cache_usage_perc`. Puntuación
  *ilustrativa*: primero las réplicas del anillo bajo el límite; entre ellas, la de menos cola.
- **Producto estándar**: la [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/) de
  Kubernetes define `InferencePool` (conjunto de endpoints de un servidor de modelos) y un **Endpoint Picker** (EPP) que elige
  endpoint por métricas como el estado de la prefix cache o la disponibilidad de LoRA, sobre gateways con ext-proc de Envoy.
  Encaja si la plataforma ya es Kubernetes; la lógica anterior es lo que pondrías dentro del EPP.

### 5.2 Rate limiting por tokens (p26)

1. El gateway tokeniza el prompt y **cobra por adelantado** `prompt_tokens + max_tokens` (o un tope por tier si no viene
   `max_tokens`) de tres *token buckets*: TPM, RPM e *inflight tokens*.
2. Al terminar, **reconcilia** con el `usage` real (devuelve lo no usado). Sin esto, castigas a quien pide `max_tokens` alto.
3. **Distribuido**: el estado de cada tenant vive en un shard elegido por consistent hashing (p28); los gateways piden
   "concesiones" pequeñas (p. ej. un 5 % del bucket, *ilustrativo*) para no ir al limitador en cada petición. El error de
   sobreconsumo está acotado por la concesión.
4. **Fallo del limitador**: *fail open* para tiers de pago con un tope local conservador por gateway, *fail closed* para free.
5. Respuesta 429 con `Retry-After`; el SDK cliente reintenta con backoff exponencial y *full jitter* (p35).

### 5.3 Autoscaling por cola y concurrencia

- **Señal**: concurrencia por réplica frente al objetivo (64 × 0,7 ≈ 45 en el 8B) y `vllm:num_requests_waiting`; TTFT p99 como
  guardarraíl. **No** `GPU_UTIL`: en decode puede marcar alto sin margen ([guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/)).
- **HPA** ([doc](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)): admite métricas custom
  (`custom.metrics.k8s.io`) y external (`external.metrics.k8s.io`); bucle cada 15 s por defecto; réplicas deseadas
  $\lceil r \cdot m_{actual}/m_{objetivo} \rceil$; ventana de estabilización de bajada de 300 s por defecto (evita oscilar).
- **Tiempo de reacción**: nodo ya disponible + pesos desde NVMe + init ≈ 1–3 min (*ilustrativo*). Si el tráfico sube un
  10 %/min, necesitas ≥ 30 % de holgura: coherente con el objetivo del 70 %. Para el 70B, además, **réplicas en espera** con
  pesos cargados y escalado **predictivo** por patrón diario (el valle es el 30 % del pico).
- **Capacidad liberada en el valle**: se presta a batch/entrenamiento preemptible del planificador (SD-02), con prioridad
  para recuperarla.

### 5.4 Prefill/decode: ¿desagregar?

- **Problema**: un prefill de 30K en el batch hace saltar el ITL de todos los decodes. vLLM V1 ya usa **chunked prefill** y
  prioriza decodes con `max_num_batched_tokens` como presupuesto ([guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/)).
- **Disaggregated prefilling de vLLM** ([doc](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)): prefill y
  decode en instancias distintas; un conector (`NixlConnector`, `LMCacheConnectorV1`, `MooncakeConnector`…) transfiere la
  KV; se configura con `--kv-transfer-config`. Está marcado como **experimental** y la doc es explícita: **no mejora el
  throughput**; sirve para ajustar TTFT e ITL por separado y controlar el ITL de cola.
- **Coste de mover KV** (70B, 2.000 tokens): 2.000 × 320 KiB ≈ 625 MiB por petición; a 200 req/s ≈ 131 GB/s agregados.
  Con 50 GB/s por NIC NDR (guía 06), ≈13 ms por petición con una NIC y ≈3 ms repartida en las 4 NICs de una réplica TP=4.
- **Decisión**: 8B y 70B "normal" → **colocated** con chunked prefill. Pool **long-context** del 70B (prompts > 8K,
  *ilustrativo*) → **desagregado**, porque es donde el prefill largo rompe el ITL de cola. Se activa solo si las métricas
  (ITL p99 frente a tamaño del prompt) lo justifican.

### 5.5 Aislamiento entre tenants

- **Prefix cache**: `cache_salt` por tenant (los bloques de tenants distintos nunca comparten hash) y `sha256` como algoritmo de
  hash, no `xxhash` (riesgo de colisión y fuga que advierte la doc de vLLM, [guía 01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals/)).
- **Rendimiento**: WFQ por tier, `maxInflightTokens` por tenant y pools dedicados para enterprise (capacidad reservada =
  réplicas que solo atienden a ese tenant).
- **MIG** no aplica a estos modelos: el perfil más pequeño de H100 es de 10 GB y el 8B en BF16 ya ocupa 16 GB
  ([guía 04](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/)). Sería para modelos pequeños o cuantizados.
- **Datos**: no se registran prompts por defecto; el metering guarda solo contadores.

---

## 6. Fallos

| Fallo | Detección | Mitigación |
| :--- | :--- | :--- |
| Réplica caída o colgada | health `/health`, timeouts del router | sacarla del anillo (remapeo ≈ $1/N$), reintento idempotente **antes** del primer token |
| Nodo de 8 GPUs fuera (XID) en pico | XID/DCGM (SD-03), réplicas no listas | N+1, réplicas en espera, *shed* de free; el nodo lo drena SD-03 |
| Presión de KV | `vllm:num_preemptions` sube, `kv_cache_usage_perc` ~100 % | `maxInflightTokens`, pool long-context, KV FP8, escalar |
| Hot spot de prefijo | cola desigual entre réplicas | carga acotada en el anillo, replicar el prefijo caliente |
| Lote enterprise de 50.000 × 30K | cola del tenant, inflight tokens | su pool reservado o cola batch de baja prioridad; nunca el pool interactivo |
| Tormenta de reintentos | 503 y 429 crecen a la vez | `Retry-After`, presupuesto de reintentos, circuit breaker por réplica (p35) |
| Limitador caído | errores/latencia del limitador | fail open acotado (pago), fail closed (free) |
| Despliegue de versión mala del motor | TTFT/errores del canario | canario por pool, rollback automático por SLO |
| Fuga entre tenants por caché | revisión de config (sal, hash) | `cache_salt` + `sha256` obligatorios en la plantilla de pool |

Radio de impacto: un pool por modelo y tier crítico; un fallo del pool long-context no toca el interactivo.

---

## 7. Trade-offs

| Decisión | Alternativa descartada | Por qué |
| :--- | :--- | :--- |
| Router prefix-aware con carga acotada | least-loaded puro | pierde el 60 % de prefijo repetido: más prefill, más GPUs |
| Autoscaling por cola/concurrencia | `GPU_UTIL` | no refleja cola ni KV en decode |
| Colocated + chunked prefill por defecto | desagregar todo | la doc de vLLM: no mejora throughput, es experimental y añade red/KV |
| Pool long-context aparte | un solo pool con `max_model_len` alto | una secuencia de 32K del 70B son 10 GiB de KV: degrada a todos |
| Límites en tokens + inflight | solo RPM | una petición de 30K no cuesta lo mismo que una de 200 |
| Pools enterprise dedicados | todo compartido con prioridades | capacidad reservada vendida = garantía que hay que poder demostrar |

---

## 8. Métricas y alertas

- **SLIs por tenant, tier y modelo**: TTFT p99, TPOT p99, disponibilidad (no 5xx), **goodput** (peticiones que cumplen TTFT y
  TPOT; `vllm bench serve --goodput`, guía 01). Los percentiles se agregan en el gateway con histogramas o sketches en
  streaming (p30); **nunca** se promedian percentiles de réplicas.
- **Métricas que explican**: `vllm:num_requests_waiting`, `vllm:request_queue_time_seconds`, `vllm:kv_cache_usage_perc`,
  `vllm:num_preemptions`, hit rate = `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`, 429 por tenant, tiempo de
  arranque de réplica, `DCGM_FI_PROF_DRAM_ACTIVE` (guía 03).
- **Alertas**: por *burn rate* del error budget, multi-ventana (página si se consume el 2 % del presupuesto de 30 días en 1 h,
  *burn rate* 14,4; ticket a ritmos menores), según el [SRE Workbook](https://sre.google/workbook/alerting-on-slos/) y la
  unidad [C2 B4.1](https://theunixroot.github.io/AI-infra-study/docs/campus/curso2/b4-sre-slos-multiregion/). Alertas de causa (cola creciente, preemptions)
  van a dashboard o ticket, no a página.

---

## 9. Coste (*ilustrativo*)

```text
 530 H100 x 4,50 USD/h (on-demand de lista, guía 06) = 2.385 USD/h
 x 730 h/mes                                         ~ 1,74 M USD/mes
 tokens/h en pico = 2,25 M x 3.600 = 8,1e9
 coste mezcla in+out a plena carga ~ 0,29 USD / 1M tokens
 imputando todo a la salida (9e8 tok/h) ~ 2,65 USD / 1M
```

Precio de lista de Nebius consultado el 2026-11-29 ([guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/));
con reservas el coste por GPU-h baja de forma notable. **Palancas** para el "bajad el precio un 50 %": (1) re-benchmark con
prefijos (la brecha 241 frente a ~85 H100 del 8B), (2) pesos y KV en FP8 (decode memory-bound: la mitad de bytes, guía 01),
(3) prestar el valle nocturno a batch preemptible, (4) tier batch asíncrono con SLO laxo que rellena huecos, (5) reservar
capacidad base y usar on-demand solo para picos.

---

## 10. Evolución

- **×10 tráfico**: el limitador y el router se shardean por tenant/modelo; varias regiones con enrutado por cercanía y
  capacidad; el anillo de prefijos es **por región** (la KV no cruza regiones).
- **B200** (180 GB, 8 TB/s; guía 06): el 70B en FP8 (70 GB) cabe en **una** GPU con ~90 GB para KV y sin TP; el techo de decode
  sube ≈2,4× por ancho de banda frente a H100. Cambia la unidad de réplica y el plan de capacidad: re-medir.
- **LoRA multi-tenant**: el router añade la disponibilidad del adaptador como señal (es justo lo que el EPP contempla).
- **Speculative decoding** para el tier interactivo: TPOT menor a cambio de más cómputo; ojo, ITL y TPOT dejan de coincidir.

---

## 11. Qué diferencia a un candidato Senior aquí

- Dice pronto que **la KV-cache y la cola** dominan, y lo demuestra con números (KV por secuencia, Little).
- Hace la cuenta **por dos caminos** y convierte la discrepancia en un plan (medir antes de comprar 500 GPUs).
- Distingue **TPM de inflight tokens** y explica por qué el segundo protege la KV.
- Cita la limitación oficial de la desagregación (experimental, no mejora throughput) y la usa solo donde paga.
- Trata la **seguridad de la prefix cache** (`cache_salt`, `sha256`) como requisito multi-tenant, no como detalle.
- Habla de **goodput y burn rate**, no de medias; y de coste por millón de tokens con fuente y fecha.

**Conexión con lo practicado**: p26 (buckets), p28 (anillo), p29 (el bucle del motor), p30 (percentiles del gateway),
p31 (gateway con *backpressure*), p35 (reintentos y circuit breaker); el [kit vLLM](../../../b2_2_vllm_vs_sglang/README.md)
produce exactamente la curva concurrencia–latencia y el hit rate que este diseño necesita.
