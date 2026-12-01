# 01 · LLM Serving internals

**Cómo usar esta guía.** 5 micro-lecturas de ≈15 min (≈75 min en total), pensadas para leerse en el móvil, una por bloque.
Cada una termina con una autoevaluación tipo entrevista: intenta responder en voz alta **antes** de desplegar la respuesta.
Las cifras de hardware y de modelos llevan su fuente enlazada al lado; las cuentas de dimensionado son *ilustrativas* y muestran
todos sus supuestos. Práctica asociada: **p29** (scheduler de continuous batching) y **p28** (consistent hashing para enrutar por
prefijo) del [Coding Gym](../../docs/campus/bootcamp/gym.md) ([uso local](../01_coding_gym/README.md)). Cifras de bolsillo:
[guía 06](06_interview_cheat_numbers.md).

---

## Micro-lectura 1 · Prefill vs Decode y el modelo Roofline (≈15 min)

### Dos fases con física distinta

Una petición a un LLM autoregresivo tiene dos fases ([Splitwise](https://arxiv.org/abs/2311.18677),
[DistServe](https://arxiv.org/abs/2401.09670)):

- **Prefill** (prompt computation): procesa los $P$ tokens del prompt **en paralelo**, escribe su KV-cache y emite el primer token.
  Es *compute-intensive*. Determina el **TTFT**.
- **Decode** (token generation): genera un token por paso; cada paso relee **todos los pesos** y **toda la KV-cache** de la
  secuencia. Es *memory-intensive*. Determina el **TPOT/ITL**.

```text
 prompt (P tokens)          salida (1 token/paso)
 +----------------+   +---+---+---+---+---+
 | PREFILL        |-->| D | D | D | D | D |--> EOS
 | GEMM (P x d)   |   +---+---+---+---+---+
 | compute-bound  |   GEMV-like, memory-bound
 +----------------+
 |<---- TTFT ---->|<-TPOT->|
```

Splitwise lo resume así: el decode "infrautiliza el cómputo" incluso con batching y *scheduling* de última generación
([Splitwise](https://arxiv.org/abs/2311.18677)).

### Roofline en una línea

El modelo Roofline ([Williams, Waterman, Patterson, 2008](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf))
acota el rendimiento de un kernel por su **intensidad aritmética** $I$ (FLOP por byte movido desde DRAM/HBM):

$$
P_{\text{alcanzable}} = \min\left(P_{\text{pico}},\; I \cdot BW\right)
$$

El **ridge point** $I^{*} = P_{\text{pico}} / BW$ separa *memory-bound* ($I < I^{*}$) de *compute-bound* ($I > I^{*}$).

```text
 FLOP/s
   ^          techo de cómputo
   |        +======================
   |       /:
   |      / :  compute-bound
   |     /  :
   |    / memory-bound
   |   /    :
   +--/-----+-------------------> I (FLOP/B)
            I* = P_pico / BW
```

**H100 SXM.** La ficha da 1.979 TFLOPS BF16 *con sparsity* y 3,35 TB/s de HBM3
([NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)); la sparsity estructurada "dobla" el rendimiento estándar
([Hopper in depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)), así que el pico **dense** es ≈989,5 TFLOPS:

$$
I^{*}_{\text{H100, BF16}} = \frac{989{,}5\times10^{12}}{3{,}35\times10^{12}} \approx 295\ \text{FLOP/B}
$$

### Intensidad del decode y del prefill

Un modelo denso de $N$ parámetros hace ≈ $2N$ FLOP por token (multiplicar y sumar por peso). En BF16 los pesos ocupan $2N$ bytes.

- **Decode con batch $B$:** se leen los pesos **una vez** por paso y se reutilizan para los $B$ tokens:
  $I \approx \frac{2NB}{2N} = B$ FLOP/B (ignorando la KV-cache, que **empeora** la cifra). Con $B=1$, $I\approx1$: ≈295× por debajo del ridge.
- **Prefill de $P$ tokens:** $I \approx P$. Un prompt de 1.000 tokens ya supera el ridge: es compute-bound.

**Techo de decode por ancho de banda** (cota superior, batch 1, *ilustrativo* con $N=8\times10^9$, BF16, 1×H100):

$$
\frac{\text{tokens}}{s} \le \frac{BW}{\text{bytes de pesos}} = \frac{3{,}35\times10^{12}}{16\times10^{9}} \approx 209
$$

Con pesos FP8 (1 B/param) el techo se duplica (≈419 tok/s): en decode **cuantizar pesos acelera porque mueve menos bytes**,
no porque haya más FLOPs. Un 70B en BF16 en una sola GPU tendría un techo de ≈24 tok/s (y además no cabe en 80 GB).

!!! tip "Frase de entrevista"
    "El decode con batch pequeño está limitado por el ancho de banda de HBM: cada token relee todos los pesos. El batching
    sube la intensidad aritmética casi linealmente hasta acercarse al ridge; por eso el throughput de serving vive o muere por
    cuántas secuencias caben a la vez en la KV-cache."

**Dónde se profundiza:** [B1.1 · Roofline](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b1-arquitectura-cuda/) (Curso 1) · [B2.1 · Prefill vs Decode](https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/) (Playbook, sección 3) · [B2.3 · disgregación prefill/decode (PDD)](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/).

### Autoevaluación

??? question "¿Por qué el decode está limitado por memoria y el prefill no?"
    En decode cada paso genera 1 token por secuencia, pero debe leer todos los pesos ($2N$ bytes en BF16) y la KV-cache:
    intensidad ≈ $B$ FLOP/B. El ridge de una H100 en BF16 es ≈295 FLOP/B, así que con batch pequeño la GPU espera a la HBM.
    El prefill procesa $P$ tokens con los mismos pesos (GEMM), intensidad ≈ $P$, y con prompts de cientos de tokens cruza el ridge.

??? question "Calcula el ridge point de una H100 SXM en BF16. ¿Qué error típico hay que evitar?"
    989,5 TFLOPS dense / 3,35 TB/s ≈ 295 FLOP/B. El error típico es usar 1.979 TFLOPS, que es la cifra **con sparsity 2:4**
    de la ficha: daría ≈591 y te haría creer que el kernel está más lejos del techo de cómputo de lo que está.

??? question "Techo teórico de tokens/s de un modelo de 8B en BF16 con batch 1 en una H100. ¿Es alcanzable?"
    3,35 TB/s / 16 GB ≈ 209 tok/s. No es alcanzable: es una cota superior que ignora lectura de KV-cache, *overheads* de
    lanzamiento de kernels y que el ancho de banda efectivo es inferior al pico. Sirve para razonar órdenes de magnitud y para
    detectar benchmarks imposibles.

??? question "¿Por qué FP8 en pesos acelera el decode aunque la GPU tenga FLOPs de sobra?"
    Porque en decode el cuello es bytes leídos por token. Pasar de 2 a 1 B/param divide por 2 el tráfico de pesos y duplica el
    techo de tokens/s. En prefill (compute-bound) la ganancia viene, en cambio, de los tensor cores FP8.

---

## Micro-lectura 2 · KV-cache: la cuenta exacta (MHA vs GQA vs MQA) (≈15 min)

### La fórmula

Por cada token y capa se guardan un vector K y otro V por cada cabeza KV:

$$
\text{bytes/token} = 2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot b
$$

- $2$: K y V. $L$: capas. $n_{kv}$: cabezas KV. $d_{head}$: dimensión por cabeza ($d_{model}/n_{heads}$). $b$: bytes por elemento
  (2 en BF16/FP16, 1 en FP8).
- Memoria de una secuencia: $\text{bytes/token} \times (\text{prompt} + \text{salida})$. Del batch: suma sobre secuencias activas.

### MHA, MQA y GQA

- **MHA**: $n_{kv} = n_{heads}$. Máxima calidad, máxima KV-cache.
- **MQA**: una sola cabeza KV compartida; reduce "drásticamente" el tamaño de K/V y el ancho de banda del decode incremental
  ([Shazeer, 2019](https://arxiv.org/abs/1911.02150)), con algo de pérdida de calidad.
- **GQA**: grupos de cabezas de query comparten una cabeza KV ($1 < n_{kv} < n_{heads}$); calidad cercana a MHA con velocidad
  comparable a MQA ([Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)).
- **MLA** (DeepSeek-V2): comprime K/V en un vector latente; el paper reporta un 93,3 % menos de KV-cache frente a DeepSeek 67B
  ([DeepSeek-V2](https://arxiv.org/abs/2405.04434)).

```text
 MHA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: k1 k2 k3 k4 k5 k6 k7 k8   (8 KV)
 GQA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: [ k1  ] [ k2  ] ...       (2 KV)
 MQA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: [        k1         ]     (1 KV)
```

### Llama 3.1 con números exactos

Hiperparámetros de la Tabla 3 del paper de Llama 3: capas 32/80/126, $d_{model}$ 4.096/8.192/16.384, cabezas 32/64/128 y
**8 cabezas KV** en los tres (GQA) ([Llama 3 Herd, Tabla 3](https://arxiv.org/abs/2407.21783)). En los tres $d_{head} = 128$.

| Modelo | $L$ | KV/token BF16 | 128K ctx |
| :--- | :---: | :---: | :---: |
| 8B | 32 | 128 KiB | 16 GiB |
| 70B | 80 | 320 KiB | 40 GiB |
| 405B | 126 | 504 KiB | 63 GiB |

Ejemplo 70B: $2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327.680$ B = 320 KiB. Si fuera **MHA** (64 cabezas KV) serían 2,5 MiB/token
(×8); con **MQA**, 40 KiB. Una sola secuencia de 128K tokens (contexto máximo de Llama 3.1, mismo paper) ocupa 40 GiB en BF16: la
mitad de una H100. Con `--kv-cache-dtype fp8` ([vLLM engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/))
la KV-cache se reduce a la mitad.

### Presupuesto de memoria de una réplica (*ilustrativo*)

Supuestos: Llama 3.1 70B en BF16, 4×H100 80 GB con TP=4, ≈70×10⁹ parámetros, se reserva un 90 % de la HBM para el motor y
5 GB/GPU para activaciones, CUDA graphs y *overheads* (supuesto, mídelo en tu despliegue).

```text
 HBM total        4 x 80 GB        = 320 GB
 reservable (90%)                  = 288 GB
 - pesos BF16     70e9 x 2 B       = 140 GB
 - activ./overh.  4 x 5 GB         =  20 GB
 = KV-cache                        ≈ 128 GB
 / 327.680 B por token             ≈ 390K tokens
   -> ~95 secuencias de 4K, ~12 de 32K
```

Moraleja: la **concurrencia máxima** la fija la KV-cache, no los FLOPs. Palancas: FP8 en KV, más GPUs (TP) o modelos con menos
$n_{kv}$. vLLM expone la ocupación en `vllm:kv_cache_usage_perc` ([vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)).

**Dónde se profundiza:** [B2.1 · Aritmética del KV-Cache (GQA y MLA)](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/) · lab real con la calculadora: [`b2_1_kv_cache/`](../../b2_1_kv_cache/README.md).

### Autoevaluación

??? question "Escribe la fórmula de KV-cache por token y aplícala a Llama 3.1 8B."
    $2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot b = 2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131.072$ B = 128 KiB/token en BF16.
    Para 8K tokens de contexto: 1 GiB por secuencia.

??? question "¿Cuánto ahorra GQA con 8 cabezas KV en Llama 3.1 70B frente a MHA? ¿Y frente a MQA?"
    MHA usaría 64 cabezas KV: 2,5 MiB/token. GQA-8: 320 KiB (8× menos). MQA: 40 KiB (otro 8× menos), pero con riesgo de
    pérdida de calidad; GQA es el compromiso que eligió Meta "para reducir el tamaño de la KV-cache durante el decode".

??? question "¿Por qué la KV-cache, y no el cómputo, limita el throughput de un servidor de inferencia?"
    El throughput en decode crece con el batch (sube la intensidad aritmética), y el batch máximo es cuántas secuencias caben a
    la vez en la HBM libre tras cargar los pesos. Sin hueco en la KV-cache, el scheduler no admite más peticiones o las expulsa.

??? question "Un cliente pide 128K de contexto con Llama 3.1 70B en 4×H100. ¿Qué le dices?"
    Una secuencia de 128K son 40 GiB de KV en BF16; con ≈128 GB libres (supuestos ilustrativos) caben ~3 secuencias
    concurrentes: el coste por petición se dispara. Opciones: KV en FP8 (×2), más GPUs/TP, limitar `--max-model-len`, prefix
    caching si los contextos se comparten, o precio diferenciado por contexto largo.

---

## Micro-lectura 3 · PagedAttention y Continuous Batching (≈15 min)

### El problema: fragmentación de la KV-cache

Los sistemas previos reservaban un bloque **contiguo** por petición del tamaño máximo posible. El paper de vLLM midió que solo el
**20,4 %–38,2 %** de la memoria de KV se usaba para estados reales de tokens; el resto era reserva, fragmentación interna y
externa ([Kwon et al., SOSP 2023](https://arxiv.org/abs/2309.06180)).

### PagedAttention = memoria virtual para la KV-cache

Inspirado en la paginación de un SO: la KV-cache de cada petición se divide en **bloques** de un número fijo de tokens
(`--block-size`; los ejemplos del diseño usan 16) que no tienen por qué ser contiguos. Una **block table** por secuencia mapea
bloques lógicos a físicos ([vLLM paged attention](https://docs.vllm.ai/en/latest/design/paged_attention/)).

```text
 Secuencia A (lógico)     Pool físico de bloques
 [blk0][blk1][blk2]       +----+----+----+----+
    |     |     |         | A0 | B0 | A2 | -- |
    |     |     +-------->+----+----+----+----+
    |     +-------------->| B1 | A1 | -- | C0 |
    +-------------------->+----+----+----+----+
 block table A = [0, 5, 2]   (-- = libre)
```

Consecuencias:

- **Fragmentación interna acotada**: como mucho, el último bloque de cada secuencia está incompleto (≤ `block_size − 1` tokens).
  En el experimento del paper, vLLM usó el **96,3 %** de la memoria de KV para tokens reales (Fig. 2) y logró **2–4×** más
  throughput a igual latencia que FasterTransformer y Orca ([paper](https://arxiv.org/abs/2309.06180)).
- **Compartición**: bloques con *reference count* permiten compartir prompts (parallel sampling, beam search, prefix caching).

### Continuous batching (iteration-level scheduling)

El batching estático espera a que **todo** el batch termine; las secuencias cortas dejan huecos. Orca propuso **iteration-level
scheduling**: el scheduler decide el batch **en cada iteración** del modelo, admitiendo nuevas peticiones y retirando las
terminadas, más *selective batching* para las operaciones que no se pueden batchear ([Orca, OSDI 22](https://www.usenix.org/conference/osdi22/presentation/yu)).

```text
 estático:   t1 t2 t3 t4 t5 t6
   req A     ## ## ## ## ## ##
   req B     ## ##  .  .  .  .   <- hueco hasta t6
 continuo:
   req A     ## ## ## ## ## ##
   req B     ## ##
   req C           ## ## ## ##   <- entra en t3
```

### Preemption cuando no cabe

Si la KV-cache se llena, vLLM **expulsa** peticiones y las **recomputa** cuando hay hueco; en V1 el modo por defecto es
`RECOMPUTE` (no `SWAP`). Si ves muchas, sube `gpu_memory_utilization` o `tensor_parallel_size`, o baja `max_num_seqs` /
`max_num_batched_tokens` ([vLLM optimization](https://docs.vllm.ai/en/latest/configuration/optimization/)). Métrica:
`vllm:num_preemptions` ([vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics/)).

!!! example "Conecta con la práctica"
    **p29 · Mini Continuous Batching Scheduler**: implementa exactamente este bucle (cola de espera, presupuesto de tokens por
    iteración, admisión y retirada). Al resolverlo, piensa en qué estado guardarías para poder hacer *preemption*.

**Dónde se profundiza:** [B2.2 · vLLM V1 vs SGLang](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/) · práctica **p29** en el [Coding Gym](../../docs/campus/bootcamp/gym.md).

### Autoevaluación

??? question "¿Qué problema resuelve PagedAttention y con qué idea?"
    La fragmentación y la sobre-reserva de KV-cache contigua (solo 20–38 % de uso útil en sistemas previos). Aplica paginación
    tipo SO: bloques de tamaño fijo no contiguos y una block table por secuencia. El desperdicio queda acotado al último bloque
    y se pueden compartir bloques entre secuencias.

??? question "¿Qué es continuous batching y por qué mejora el throughput?"
    Planificar a nivel de iteración (Orca): en cada paso entran peticiones nuevas y salen las terminadas, en vez de esperar al
    final del batch más largo. Mantiene el batch lleno, sube la intensidad aritmética del decode y elimina los huecos que dejan
    las salidas cortas.

??? question "Tu dashboard muestra `vllm:num_preemptions` subiendo y la latencia E2E empeorando. ¿Qué haces?"
    Hay presión de KV-cache: se expulsan y recomputan secuencias. Mira `vllm:kv_cache_usage_perc` y la distribución de
    longitudes. Acciones: más memoria para KV (`gpu_memory_utilization`, TP mayor, KV en FP8), limitar concurrencia
    (`max_num_seqs`) o `max_model_len`, o escalar réplicas.

??? question "¿Por qué un `block_size` muy grande es malo y uno muy pequeño también?"
    Grande: más fragmentación interna (último bloque medio vacío) y menos granularidad para compartir prefijos. Pequeño: block
    tables más largas y más indirecciones/metadatos por token en el kernel de atención. Es un compromiso; el diseño de vLLM usa
    16 en sus ejemplos.

---

## Micro-lectura 4 · Chunked Prefill, Prefix Caching y desagregación (≈15 min)

### Interferencia prefill–decode

Si un prompt largo entra en el batch, esa iteración tarda mucho más y **todos** los decodes en curso sufren un salto de latencia
(ITL). Sarathi-Serve propuso **chunked prefills**: partir el prefill en trozos de tamaño similar y crear *stall-free schedules*
que añaden peticiones nuevas sin pausar los decodes ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)).

```text
 sin chunking:  [D D D][PPPPPPPPPPPP][D D D]
                        ^ los decodes esperan
 con chunking:  [D D D P P][D D D P P][D D D P P]
                presupuesto fijo de tokens/iteración
```

En **vLLM V1** el chunked prefill está activo por defecto cuando es posible; el scheduler **prioriza los decodes** y rellena el
presupuesto `max_num_batched_tokens` con prefills, troceando los que no caben
([vLLM optimization](https://docs.vllm.ai/en/latest/configuration/optimization/)). El scheduler V1 representa cada decisión como
`{request_id: num_tokens}` sin distinguir prefill y decode ([blog vLLM V1](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)).

Ajuste según la doc oficial:

- `max_num_batched_tokens` **pequeño** (p. ej. 2048): mejor ITL (menos prefill por iteración).
- **Grande**: mejor TTFT; para throughput recomiendan > 8192, sobre todo con modelos pequeños en GPUs grandes.

### Prefix caching

Muchos prompts comparten prefijo (system prompt, few-shot, historial de chat, documentos de RAG). vLLM aplica un **hash por
bloque** que encadena el hash del bloque padre, los tokens del bloque y *extra hashes* (LoRA, multimodal, `cache_salt` para
aislar tenants). Solo se cachean **bloques llenos**; los bloques libres forman una cola y se **expulsan en orden LRU**; un bloque
en uso tiene `ref_cnt > 0` y no se expulsa ([vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)).

```text
 bloque 0: h0 = H(None, tok[0:16])
 bloque 1: h1 = H(h0,   tok[16:32])
 bloque 2: h2 = H(h1,   tok[32:48])
 -> igual prefijo => igual cadena de hashes => hit
```

Detalle de seguridad: el algoritmo por defecto es `sha256`; `xxhash` es más rápido pero no criptográfico y la doc advierte de
riesgo de colisión y fuga de información entre tenants (`--prefix-caching-hash-algo`). Métricas: `vllm:prefix_cache_queries` y
`vllm:prefix_cache_hits` ([vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)). SGLang hace lo mismo con un árbol
radix (**RadixAttention**) ([SGLang](https://arxiv.org/abs/2312.07104)).

**Enrutado cache-aware.** Con varias réplicas, el hit rate depende de mandar el mismo prefijo a la misma réplica: hash del
prefijo (o del `session_id`) sobre un anillo de **consistent hashing** con nodos virtuales, de modo que añadir o quitar réplicas
solo remapee una fracción de claves. Es el ejercicio **p28** del Coding Gym.

### Desagregación prefill/decode

DistServe asigna prefill y decode a **GPUs distintas**, eliminando la interferencia y permitiendo paralelismo distinto por fase;
optimiza el **goodput** (peticiones/s que cumplen TTFT y TPOT) ([DistServe](https://arxiv.org/abs/2401.09670)). Splitwise
hace lo mismo y transfiere el estado (KV) por el interconectado rápido del clúster ([Splitwise](https://arxiv.org/abs/2311.18677)).
Coste: mover la KV-cache entre máquinas (red rápida, colocación consciente de la topología).

**Dónde se profundiza:** [B2.4 · Prefix caching en cargas agénticas](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/) · [B4.3 · PDD, LMCache y routing cache-aware](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/) · práctica **p28** en el [Coding Gym](../../docs/campus/bootcamp/gym.md).

### Autoevaluación

??? question "¿Qué es chunked prefill y qué compromiso ajusta `max_num_batched_tokens`?"
    Trocear prefills largos para mezclarlos con decodes bajo un presupuesto fijo de tokens por iteración (Sarathi-Serve). Un
    presupuesto pequeño protege el ITL; uno grande mejora TTFT y throughput. vLLM V1 lo activa por defecto y prioriza los decodes.

??? question "¿Cómo identifica vLLM que dos peticiones comparten prefijo?"
    Con un hash por bloque que incluye el hash del bloque padre, los tokens del bloque y extras (LoRA, imágenes, salt). Dos
    prompts con el mismo prefijo generan la misma cadena de hashes. Solo se cachean bloques llenos; los libres se expulsan LRU.

??? question "Tienes 8 réplicas y el hit rate de prefix cache es bajo pese a usar un system prompt común. ¿Por qué y cómo lo arreglas?"
    El balanceador reparte aleatoriamente y cada réplica calienta su propia caché. Enruta por hash de prefijo o sesión con
    consistent hashing (p28) para que el mismo prefijo caiga en la misma réplica, con un límite de carga para no crear hot spots.

??? question "¿Cuándo desagregarías prefill y decode?"
    Con SLAs estrictos y simultáneos de TTFT y TPOT, prompts largos y tráfico suficiente para llenar dos pools. Permite escalar y
    paralelizar cada fase por separado. Requiere red rápida para transferir KV y complica el scheduling; con tráfico bajo,
    chunked prefill en un pool único suele bastar.

??? question "¿Por qué `xxhash` en prefix caching puede ser un problema en un servicio multi-tenant?"
    No es criptográfico: una colisión haría reutilizar KV de otro prefijo, con resultados incorrectos o fuga de información
    entre tenants. La doc de vLLM lo advierte; en multi-tenant usa `sha256` y `cache_salt` por tenant.

---

## Micro-lectura 5 · Métricas de latencia y dimensionado de réplicas por SLA (≈15 min)

### Definiciones que te van a pedir con precisión

- **TTFT** (*time to first token*): llegada → primer token. Incluye cola + prefill.
- **TPOT** (*time per output token*) por petición: $\text{TPOT} = \frac{E2E - TTFT}{n_{out} - 1}$
  (`vllm:request_time_per_output_token_seconds`).
- **ITL** (*inter-token latency*): tiempo entre salidas consecutivas en streaming (`vllm:inter_token_latency_seconds`). Se
  aproxima al TPOT cuando cada salida trae un token; difiere con speculative decoding o salidas agrupadas.
- **E2E**: $E2E = TTFT + (n_{out}-1)\cdot TPOT$ (`vllm:e2e_request_latency_seconds`).

Fuente de las definiciones y nombres: [vLLM metrics design](https://docs.vllm.ai/en/latest/design/metrics/). Métricas de
servidor que **explican** las de petición: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`.

```text
 llegada  inicio     1er tok              fin
   |--cola--|-prefill-|-d-|-d-|-d-|-d-|
   |<----- TTFT ----->|
                      |<- (n-1) x TPOT ->|
   |<------------------ E2E ------------>|
```

### Medir antes de dimensionar

`vllm bench serve` genera carga y reporta percentiles: `--request-rate` (Poisson por defecto; `--burstiness` < 1 la hace más
racheada), `--max-concurrency`, `--percentile-metrics ttft,tpot,itl,e2el`, `--metric-percentiles 50,90,99` y `--goodput
ttft:500 tpot:50` (SLO en ms, definición de DistServe) ([vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/)).
Mide con **tu** distribución de longitudes: la media engaña, el p99 decide.

### Little's Law

En un sistema estable, la concurrencia media $L$ es la tasa de llegada $\lambda$ por el tiempo en el sistema $W$
([Little, 1961](https://doi.org/10.1287/opre.9.3.383)):

$$
L = \lambda \cdot W
$$

### Receta de dimensionado (ejemplo *ilustrativo*)

Supuestos (todos inventados para el ejemplo): Llama 3.1 8B BF16 en 1×H100 por réplica; tráfico $\lambda = 20$ req/s;
1.000 tokens de entrada y 250 de salida; SLA p99 TTFT ≤ 0,5 s y TPOT ≤ 40 ms. Un benchmark previo (hipotético) dice que una
réplica sostiene **64 peticiones concurrentes** cumpliendo ese SLA.

1. **Tiempo en sistema** en el peor caso aceptable: $W = 0{,}5 + 249 \times 0{,}040 \approx 10{,}5$ s.
2. **Concurrencia necesaria**: $L = 20 \times 10{,}46 \approx 209$ peticiones en vuelo.
3. **Réplicas brutas**: $\lceil 209 / 64 \rceil = 4$.
4. **Margen** (objetivo 70 % de la capacidad medida para absorber ráfagas): $\lceil 209 / (64 \times 0{,}7) \rceil = 5$.
5. **N+1** para fallos y despliegues: **6 réplicas**.
6. **Comprobación de KV**: 64 secuencias × 1.250 tokens × 128 KiB ≈ 9,8 GiB, que cabe en la HBM libre (≈51 GB tras pesos y
   *overheads* supuestos). Si no cupiera, el límite real sería la KV-cache, no el SLA.

```text
 lambda --> [LB cache-aware] --> réplica 1..N
   20 req/s        |              (64 conc. c/u)
                   v
 L = lambda x W = 209 -> N = 209/(64x0,7) -> 5 (+1)
```

Señales de que te has quedado corto: `vllm:num_requests_waiting` creciendo de forma sostenida, TTFT p99 subiendo (es cola, no
prefill) y preemptions. El autoescalado por **cola/concurrencia** reacciona mejor que por utilización de GPU, que en decode puede
parecer alta sin que haya margen.

**Dónde se profundiza:** [B2.2 · arnés de métricas TTFT/ITL con percentiles](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/) · [B5.1 · benchmarking reproducible](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/). El dimensionado por SLA con Little's Law solo está en esta guía.

### Autoevaluación

??? question "Define TTFT, TPOT e ITL. ¿Por qué pueden diferir TPOT e ITL?"
    TTFT: llegada → primer token (cola + prefill). TPOT: (E2E − TTFT)/(n−1) por petición. ITL: hueco entre salidas
    consecutivas. Difieren cuando una salida agrupa varios tokens (speculative decoding) o cuando promedias por petición frente
    a por evento.

??? question "Te piden dimensionar un servicio: 20 req/s, 250 tokens de salida, TPOT 40 ms, TTFT 0,5 s. ¿Cómo lo planteas?"
    Primero mido la capacidad de una réplica con `vllm bench serve` y mi distribución real (concurrencia máxima que cumple el SLA
    en p99). Luego Little: $L = \lambda W \approx 20 \times 10{,}5 \approx 209$. Réplicas = L / concurrencia por réplica, con
    margen (≈70 %) y N+1. Compruebo que la KV-cache soporta esa concurrencia.

??? question "El TTFT p99 se ha triplicado pero el TPOT está estable. ¿Qué miras primero?"
    Cola: `vllm:num_requests_waiting` y `vllm:request_queue_time_seconds`. Si la cola crece, falta capacidad (escalar) o hay
    ráfagas. Si no, prompts más largos (histograma de `vllm:request_prompt_tokens`) o caída del hit rate de prefix cache.

??? question "¿Por qué no autoescalar por `GPU utilization`?"
    En decode memory-bound la "utilización" puede marcar alto con poco trabajo útil y no refleja la cola ni la KV-cache. Mejor
    señales de saturación del servicio: peticiones en espera, concurrencia, TTFT p99 y ocupación de KV-cache.

??? question "¿Qué es goodput y por qué importa más que el throughput?"
    Peticiones por segundo que **cumplen** el SLO (TTFT y TPOT), concepto de DistServe que `vllm bench serve --goodput` mide.
    Un sistema puede subir throughput a costa de violar latencias; el negocio cobra por respuestas útiles dentro del SLA.

---

## Fuentes

- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (SOSP 2023): <https://arxiv.org/abs/2309.06180>
- Yu et al., *Orca* (OSDI 22): <https://www.usenix.org/conference/osdi22/presentation/yu>
- Agrawal et al., *Sarathi-Serve*: <https://arxiv.org/abs/2403.02310>
- Zhong et al., *DistServe*: <https://arxiv.org/abs/2401.09670>
- Patel et al., *Splitwise*: <https://arxiv.org/abs/2311.18677>
- Shazeer, *Multi-Query Attention*: <https://arxiv.org/abs/1911.02150>
- Ainslie et al., *GQA*: <https://arxiv.org/abs/2305.13245>
- DeepSeek-AI, *DeepSeek-V2* (MLA): <https://arxiv.org/abs/2405.04434>
- Llama Team, *The Llama 3 Herd of Models* (Tabla 3): <https://arxiv.org/abs/2407.21783>
- Zheng et al., *SGLang / RadixAttention*: <https://arxiv.org/abs/2312.07104>
- Williams, Waterman, Patterson, *Roofline* (UCB TR 2008): <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf>
- Little, *A Proof for the Queuing Formula L = λW* (1961): <https://doi.org/10.1287/opre.9.3.383>
- NVIDIA H100 (ficha): <https://www.nvidia.com/en-us/data-center/h100/>
- NVIDIA, *Hopper Architecture In-Depth*: <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
- vLLM docs (consultadas 2026-11-29, rama `latest`): [métricas (diseño)](https://docs.vllm.ai/en/latest/design/metrics/),
  [métricas (uso)](https://docs.vllm.ai/en/latest/usage/metrics/), [optimización](https://docs.vllm.ai/en/latest/configuration/optimization/),
  [engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/), [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/),
  [paged attention](https://docs.vllm.ai/en/latest/design/paged_attention/), [bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/)
- vLLM, *V1 alpha release* (blog): <https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>
