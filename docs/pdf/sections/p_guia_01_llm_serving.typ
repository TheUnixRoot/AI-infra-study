#import "../theme.typ": *

= 01 · LLM Serving internals

*Cómo usar esta guía.* 5 micro-lecturas de ≈15 min (≈75 min en total), pensadas para leerse en el móvil, una por bloque.
Cada una termina con una autoevaluación tipo entrevista: intenta responder en voz alta *antes* de desplegar la respuesta.
Las cifras de hardware y de modelos llevan su fuente enlazada al lado; las cuentas de dimensionado son _ilustrativas_ y muestran
todos sus supuestos. Práctica asociada: *p29* (scheduler de continuous batching) y *p28* (consistent hashing para enrutar por
prefijo) del #web-link("docs/campus/bootcamp/gym.md")[Coding Gym] (#web-link("ai_infra_bootcamp/01_coding_gym/README.md")[uso local]). Cifras de bolsillo:
#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06]\.

== Micro-lectura 1 · Prefill vs Decode y el modelo Roofline (≈15 min)

=== Dos fases con física distinta

Una petición a un LLM autoregresivo tiene dos fases (#link("https://arxiv.org/abs/2311.18677")[Splitwise],
#link("https://arxiv.org/abs/2401.09670")[DistServe]):

- *Prefill* (prompt computation): procesa los $P$ tokens del prompt *en paralelo*, escribe su KV-cache y emite el primer token.
  Es _compute-intensive_. Determina el *TTFT*.
- *Decode* (token generation): genera un token por paso; cada paso relee *todos los pesos* y *toda la KV-cache* de la
  secuencia. Es _memory-intensive_. Determina el *TPOT/ITL*.

```text
 prompt (P tokens)          salida (1 token/paso)
 +----------------+   +---+---+---+---+---+
 | PREFILL        |-->| D | D | D | D | D |--> EOS
 | GEMM (P x d)   |   +---+---+---+---+---+
 | compute-bound  |   GEMV-like, memory-bound
 +----------------+
 |<---- TTFT ---->|<-TPOT->|
```

Splitwise lo resume así: el decode "infrautiliza el cómputo" incluso con batching y _scheduling_ de última generación
(#link("https://arxiv.org/abs/2311.18677")[Splitwise]).

=== Roofline en una línea

El modelo Roofline (#link("https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf")[Williams, Waterman, Patterson, 2008])
acota el rendimiento de un kernel por su *intensidad aritmética* $I$ (FLOP por byte movido desde DRAM/HBM):

$ P_("alcanzable") = min ( P_("pico") , med I dot B W ) $

El *ridge point* $I^* = P_("pico") \/ B W$ separa _memory-bound_ ($I < I^*$) de _compute-bound_ ($I > I^*$).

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

*H100 SXM.* La ficha da 1.979 TFLOPS BF16 _con sparsity_ y 3,35 TB/s de HBM3
(#link("https://www.nvidia.com/en-us/data-center/h100/")[NVIDIA H100]); la sparsity estructurada "dobla" el rendimiento estándar
(#link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth]), así que el pico *dense* es ≈989,5 TFLOPS:

$ I^*_("H100, BF16") = (989","5 times 10^(12))/(3","35 times 10^(12)) approx 295 space "FLOP/B" $

=== Intensidad del decode y del prefill

Un modelo denso de $N$ parámetros hace ≈ $2 N$ FLOP por token (multiplicar y sumar por peso). En BF16 los pesos ocupan $2 N$ bytes.

- *Decode con batch $B$:* se leen los pesos *una vez* por paso y se reutilizan para los $B$ tokens:
  $I approx (2 N B)/(2 N) = B$ FLOP/B (ignorando la KV-cache, que *empeora* la cifra). Con $B = 1$, $I approx 1$: ≈295× por debajo del ridge.
- *Prefill de $P$ tokens:* $I approx P$. Un prompt de 1.000 tokens ya supera el ridge: es compute-bound.

*Techo de decode por ancho de banda* (cota superior, batch 1, _ilustrativo_ con $N = 8 times 10^9$, BF16, 1×H100):

$ ("tokens")/(s) <= (B W)/("bytes de pesos") = (3","35 times 10^(12))/(16 times 10^9) approx 209 $

Con pesos FP8 (1 B/param) el techo se duplica (≈419 tok/s): en decode *cuantizar pesos acelera porque mueve menos bytes*,
no porque haya más FLOPs. Un 70B en BF16 en una sola GPU tendría un techo de ≈24 tok/s (y además no cabe en 80 GB).

#admonicion("tip", [Frase de entrevista])[
  "El decode con batch pequeño está limitado por el ancho de banda de HBM: cada token relee todos los pesos. El batching
  sube la intensidad aritmética casi linealmente hasta acercarse al ridge; por eso el throughput de serving vive o muere por
  cuántas secuencias caben a la vez en la KV-cache."
]
*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b1-arquitectura-cuda/")[B1.1 · Roofline] (Curso 1) · #link("https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/")[B2.1 · Prefill vs Decode] (Playbook, sección 3) · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.3 · disgregación prefill/decode (PDD)]\.

=== Autoevaluación

#pregunta([¿Por qué el decode está limitado por memoria y el prefill no?])[
  En decode cada paso genera 1 token por secuencia, pero debe leer todos los pesos ($2 N$ bytes en BF16) y la KV-cache:
  intensidad ≈ $B$ FLOP/B. El ridge de una H100 en BF16 es ≈295 FLOP/B, así que con batch pequeño la GPU espera a la HBM.
  El prefill procesa $P$ tokens con los mismos pesos (GEMM), intensidad ≈ $P$, y con prompts de cientos de tokens cruza el ridge.
]
#pregunta([Calcula el ridge point de una H100 SXM en BF16. ¿Qué error típico hay que evitar?])[
  989,5 TFLOPS dense / 3,35 TB/s ≈ 295 FLOP/B. El error típico es usar 1.979 TFLOPS, que es la cifra *con sparsity 2:4*
  de la ficha: daría ≈591 y te haría creer que el kernel está más lejos del techo de cómputo de lo que está.
]
#pregunta([Techo teórico de tokens/s de un modelo de 8B en BF16 con batch 1 en una H100. ¿Es alcanzable?])[
  3,35 TB/s / 16 GB ≈ 209 tok/s. No es alcanzable: es una cota superior que ignora lectura de KV-cache, _overheads_ de
  lanzamiento de kernels y que el ancho de banda efectivo es inferior al pico. Sirve para razonar órdenes de magnitud y para
  detectar benchmarks imposibles.
]
#pregunta([¿Por qué FP8 en pesos acelera el decode aunque la GPU tenga FLOPs de sobra?])[
  Porque en decode el cuello es bytes leídos por token. Pasar de 2 a 1 B/param divide por 2 el tráfico de pesos y duplica el
  techo de tokens/s. En prefill (compute-bound) la ganancia viene, en cambio, de los tensor cores FP8.
]

== Micro-lectura 2 · KV-cache: la cuenta exacta (MHA vs GQA vs MQA) (≈15 min)

=== La fórmula

Por cada token y capa se guardan un vector K y otro V por cada cabeza KV:

$ "bytes/token" = 2 dot L dot n_(k v) dot d_(h e a d) dot b $

- $2$: K y V. $L$: capas. $n_(k v)$: cabezas KV. $d_(h e a d)$: dimensión por cabeza ($d_(m o d e l) \/ n_(h e a d s)$). $b$: bytes por elemento
  (2 en BF16/FP16, 1 en FP8).
- Memoria de una secuencia: $"bytes/token" times ( "prompt" + "salida" )$. Del batch: suma sobre secuencias activas.

=== MHA, MQA y GQA

- *MHA*: $n_(k v) = n_(h e a d s)$. Máxima calidad, máxima KV-cache.
- *MQA*: una sola cabeza KV compartida; reduce "drásticamente" el tamaño de K/V y el ancho de banda del decode incremental
  (#link("https://arxiv.org/abs/1911.02150")[Shazeer, 2019]), con algo de pérdida de calidad.
- *GQA*: grupos de cabezas de query comparten una cabeza KV ($1 < n_(k v) < n_(h e a d s)$); calidad cercana a MHA con velocidad
  comparable a MQA (#link("https://arxiv.org/abs/2305.13245")[Ainslie et al., 2023]).
- *MLA* (DeepSeek-V2): comprime K/V en un vector latente; el paper reporta un 93,3 % menos de KV-cache frente a DeepSeek 67B
  (#link("https://arxiv.org/abs/2405.04434")[DeepSeek-V2]).

```text
 MHA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: k1 k2 k3 k4 k5 k6 k7 k8   (8 KV)
 GQA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: [ k1  ] [ k2  ] ...       (2 KV)
 MQA  Q: h1 h2 h3 h4 h5 h6 h7 h8
      KV: [        k1         ]     (1 KV)
```

=== Llama 3.1 con números exactos

Hiperparámetros de la Tabla 3 del paper de Llama 3: capas 32/80/126, $d_(m o d e l)$ 4.096/8.192/16.384, cabezas 32/64/128 y
*8 cabezas KV* en los tres (GQA) (#link("https://arxiv.org/abs/2407.21783")[Llama 3 Herd, Tabla 3]). En los tres $d_(h e a d) = 128$.

#styled-table(
  columns: (0.8fr, 0.6fr, 1.7fr, 1.1fr),
  headers: ([Modelo], [$L$], [KV/token BF16], [128K ctx]),
  rows: (
    ([8B], [32], [128 KiB], [16 GiB]),
    ([70B], [80], [320 KiB], [40 GiB]),
    ([405B], [126], [504 KiB], [63 GiB]),
  ),
)

Ejemplo 70B: $2 dot 80 dot 8 dot 128 dot 2 = 327.680$ B = 320 KiB. Si fuera *MHA* (64 cabezas KV) serían 2,5 MiB/token
(×8); con *MQA*, 40 KiB. Una sola secuencia de 128K tokens (contexto máximo de Llama 3.1, mismo paper) ocupa 40 GiB en BF16: la
mitad de una H100. Con `--kv-cache-dtype fp8` (#link("https://docs.vllm.ai/en/latest/configuration/engine_args/")[vLLM engine args])
la KV-cache se reduce a la mitad.

=== Presupuesto de memoria de una réplica (_ilustrativo_)

Supuestos: Llama 3.1 70B en BF16, 4×H100 80 GB con TP=4, ≈70×10⁹ parámetros, se reserva un 90 % de la HBM para el motor y
5 GB/GPU para activaciones, CUDA graphs y _overheads_ (supuesto, mídelo en tu despliegue).

```text
 HBM total        4 x 80 GB        = 320 GB
 reservable (90%)                  = 288 GB
 - pesos BF16     70e9 x 2 B       = 140 GB
 - activ./overh.  4 x 5 GB         =  20 GB
 = KV-cache                        ≈ 128 GB
 / 327.680 B por token             ≈ 390K tokens
   -> ~95 secuencias de 4K, ~12 de 32K
```

Moraleja: la *concurrencia máxima* la fija la KV-cache, no los FLOPs. Palancas: FP8 en KV, más GPUs (TP) o modelos con menos
$n_(k v)$. vLLM expone la ocupación en `vllm:kv_cache_usage_perc` (#link("https://docs.vllm.ai/en/latest/design/metrics/")[vLLM metrics]).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.1 · Aritmética del KV-Cache (GQA y MLA)] · lab real con la calculadora: #web-link("b2_1_kv_cache/README.md")[`b2_1_kv_cache/`]\.

=== Autoevaluación

#pregunta([Escribe la fórmula de KV-cache por token y aplícala a Llama 3.1 8B.])[
  $2 dot L dot n_(k v) dot d_(h e a d) dot b = 2 dot 32 dot 8 dot 128 dot 2 = 131.072$ B = 128 KiB/token en BF16.
  Para 8K tokens de contexto: 1 GiB por secuencia.
]
#pregunta([¿Cuánto ahorra GQA con 8 cabezas KV en Llama 3.1 70B frente a MHA? ¿Y frente a MQA?])[
  MHA usaría 64 cabezas KV: 2,5 MiB/token. GQA-8: 320 KiB (8× menos). MQA: 40 KiB (otro 8× menos), pero con riesgo de
  pérdida de calidad; GQA es el compromiso que eligió Meta "para reducir el tamaño de la KV-cache durante el decode".
]
#pregunta([¿Por qué la KV-cache, y no el cómputo, limita el throughput de un servidor de inferencia?])[
  El throughput en decode crece con el batch (sube la intensidad aritmética), y el batch máximo es cuántas secuencias caben a
  la vez en la HBM libre tras cargar los pesos. Sin hueco en la KV-cache, el scheduler no admite más peticiones o las expulsa.
]
#pregunta([Un cliente pide 128K de contexto con Llama 3.1 70B en 4×H100. ¿Qué le dices?])[
  Una secuencia de 128K son 40 GiB de KV en BF16; con ≈128 GB libres (supuestos ilustrativos) caben \~3 secuencias
  concurrentes: el coste por petición se dispara. Opciones: KV en FP8 (×2), más GPUs/TP, limitar `--max-model-len`, prefix
  caching si los contextos se comparten, o precio diferenciado por contexto largo.
]

== Micro-lectura 3 · PagedAttention y Continuous Batching (≈15 min)

=== El problema: fragmentación de la KV-cache

Los sistemas previos reservaban un bloque *contiguo* por petición del tamaño máximo posible. El paper de vLLM midió que solo el
*20,4 %–38,2 %* de la memoria de KV se usaba para estados reales de tokens; el resto era reserva, fragmentación interna y
externa (#link("https://arxiv.org/abs/2309.06180")[Kwon et al., SOSP 2023]).

=== PagedAttention = memoria virtual para la KV-cache

Inspirado en la paginación de un SO: la KV-cache de cada petición se divide en *bloques* de un número fijo de tokens
(`--block-size`; los ejemplos del diseño usan 16) que no tienen por qué ser contiguos. Una *block table* por secuencia mapea
bloques lógicos a físicos (#link("https://docs.vllm.ai/en/latest/design/paged_attention/")[vLLM paged attention]).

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

- *Fragmentación interna acotada*: como mucho, el último bloque de cada secuencia está incompleto (≤ `block_size − 1` tokens).
  En el experimento del paper, vLLM usó el *96,3 %* de la memoria de KV para tokens reales (Fig. 2) y logró *2–4×* más
  throughput a igual latencia que FasterTransformer y Orca (#link("https://arxiv.org/abs/2309.06180")[paper]).
- *Compartición*: bloques con _reference count_ permiten compartir prompts (parallel sampling, beam search, prefix caching).

=== Continuous batching (iteration-level scheduling)

El batching estático espera a que *todo* el batch termine; las secuencias cortas dejan huecos. Orca propuso *iteration-level
scheduling*: el scheduler decide el batch *en cada iteración* del modelo, admitiendo nuevas peticiones y retirando las
terminadas, más _selective batching_ para las operaciones que no se pueden batchear (#link("https://www.usenix.org/conference/osdi22/presentation/yu")[Orca, OSDI 22]).

```text
 estático:   t1 t2 t3 t4 t5 t6
   req A     ## ## ## ## ## ##
   req B     ## ##  .  .  .  .   <- hueco hasta t6
 continuo:
   req A     ## ## ## ## ## ##
   req B     ## ##
   req C           ## ## ## ##   <- entra en t3
```

=== Preemption cuando no cabe

Si la KV-cache se llena, vLLM *expulsa* peticiones y las *recomputa* cuando hay hueco; en V1 el modo por defecto es
`RECOMPUTE` (no `SWAP`). Si ves muchas, sube `gpu_memory_utilization` o `tensor_parallel_size`, o baja `max_num_seqs` /
`max_num_batched_tokens` (#link("https://docs.vllm.ai/en/latest/configuration/optimization/")[vLLM optimization]). Métrica:
`vllm:num_preemptions` (#link("https://docs.vllm.ai/en/latest/usage/metrics/")[vLLM metrics]).

#admonicion("example", [Conecta con la práctica])[
  *p29 · Mini Continuous Batching Scheduler*: implementa exactamente este bucle (cola de espera, presupuesto de tokens por
  iteración, admisión y retirada). Al resolverlo, piensa en qué estado guardarías para poder hacer _preemption_.
]
*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.2 · vLLM V1 vs SGLang] · práctica *p29* en el #web-link("docs/campus/bootcamp/gym.md")[Coding Gym]\.

=== Autoevaluación

#pregunta([¿Qué problema resuelve PagedAttention y con qué idea?])[
  La fragmentación y la sobre-reserva de KV-cache contigua (solo 20–38 % de uso útil en sistemas previos). Aplica paginación
  tipo SO: bloques de tamaño fijo no contiguos y una block table por secuencia. El desperdicio queda acotado al último bloque
  y se pueden compartir bloques entre secuencias.
]
#pregunta([¿Qué es continuous batching y por qué mejora el throughput?])[
  Planificar a nivel de iteración (Orca): en cada paso entran peticiones nuevas y salen las terminadas, en vez de esperar al
  final del batch más largo. Mantiene el batch lleno, sube la intensidad aritmética del decode y elimina los huecos que dejan
  las salidas cortas.
]
#pregunta([Tu dashboard muestra `vllm:num_preemptions` subiendo y la latencia E2E empeorando. ¿Qué haces?])[
  Hay presión de KV-cache: se expulsan y recomputan secuencias. Mira `vllm:kv_cache_usage_perc` y la distribución de
  longitudes. Acciones: más memoria para KV (`gpu_memory_utilization`, TP mayor, KV en FP8), limitar concurrencia
  (`max_num_seqs`) o `max_model_len`, o escalar réplicas.
]
#pregunta([¿Por qué un `block_size` muy grande es malo y uno muy pequeño también?])[
  Grande: más fragmentación interna (último bloque medio vacío) y menos granularidad para compartir prefijos. Pequeño: block
  tables más largas y más indirecciones/metadatos por token en el kernel de atención. Es un compromiso; el diseño de vLLM usa
  16 en sus ejemplos.
]

== Micro-lectura 4 · Chunked Prefill, Prefix Caching y desagregación (≈15 min)

=== Interferencia prefill–decode

Si un prompt largo entra en el batch, esa iteración tarda mucho más y *todos* los decodes en curso sufren un salto de latencia
(ITL). Sarathi-Serve propuso *chunked prefills*: partir el prefill en trozos de tamaño similar y crear _stall-free schedules_
que añaden peticiones nuevas sin pausar los decodes (#link("https://arxiv.org/abs/2403.02310")[Sarathi-Serve]).

```text
 sin chunking:  [D D D][PPPPPPPPPPPP][D D D]
                        ^ los decodes esperan
 con chunking:  [D D D P P][D D D P P][D D D P P]
                presupuesto fijo de tokens/iteración
```

En *vLLM V1* el chunked prefill está activo por defecto cuando es posible; el scheduler *prioriza los decodes* y rellena el
presupuesto `max_num_batched_tokens` con prefills, troceando los que no caben
(#link("https://docs.vllm.ai/en/latest/configuration/optimization/")[vLLM optimization]). El scheduler V1 representa cada decisión como
`{request_id: num_tokens}` sin distinguir prefill y decode (#link("https://blog.vllm.ai/2025/01/27/v1-alpha-release.html")[blog vLLM V1]).

Ajuste según la doc oficial:

- `max_num_batched_tokens` *pequeño* (p. ej. 2048): mejor ITL (menos prefill por iteración).
- *Grande*: mejor TTFT; para throughput recomiendan > 8192, sobre todo con modelos pequeños en GPUs grandes.

=== Prefix caching

Muchos prompts comparten prefijo (system prompt, few-shot, historial de chat, documentos de RAG). vLLM aplica un *hash por
bloque* que encadena el hash del bloque padre, los tokens del bloque y _extra hashes_ (LoRA, multimodal, `cache_salt` para
aislar tenants). Solo se cachean *bloques llenos*; los bloques libres forman una cola y se *expulsan en orden LRU*; un bloque
en uso tiene `ref_cnt > 0` y no se expulsa (#link("https://docs.vllm.ai/en/latest/design/prefix_caching/")[vLLM prefix caching]).

```text
 bloque 0: h0 = H(None, tok[0:16])
 bloque 1: h1 = H(h0,   tok[16:32])
 bloque 2: h2 = H(h1,   tok[32:48])
 -> igual prefijo => igual cadena de hashes => hit
```

Detalle de seguridad: el algoritmo por defecto es `sha256`; `xxhash` es más rápido pero no criptográfico y la doc advierte de
riesgo de colisión y fuga de información entre tenants (`--prefix-caching-hash-algo`). Métricas: `vllm:prefix_cache_queries` y
`vllm:prefix_cache_hits` (#link("https://docs.vllm.ai/en/latest/design/metrics/")[vLLM metrics]). SGLang hace lo mismo con un árbol
radix (*RadixAttention*) (#link("https://arxiv.org/abs/2312.07104")[SGLang]).

*Enrutado cache-aware.* Con varias réplicas, el hit rate depende de mandar el mismo prefijo a la misma réplica: hash del
prefijo (o del `session_id`) sobre un anillo de *consistent hashing* con nodos virtuales, de modo que añadir o quitar réplicas
solo remapee una fracción de claves. Es el ejercicio *p28* del Coding Gym.

=== Desagregación prefill/decode

DistServe asigna prefill y decode a *GPUs distintas*, eliminando la interferencia y permitiendo paralelismo distinto por fase;
optimiza el *goodput* (peticiones/s que cumplen TTFT y TPOT) (#link("https://arxiv.org/abs/2401.09670")[DistServe]). Splitwise
hace lo mismo y transfiere el estado (KV) por el interconectado rápido del clúster (#link("https://arxiv.org/abs/2311.18677")[Splitwise]).
Coste: mover la KV-cache entre máquinas (red rápida, colocación consciente de la topología).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.4 · Prefix caching en cargas agénticas] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.3 · PDD, LMCache y routing cache-aware] · práctica *p28* en el #web-link("docs/campus/bootcamp/gym.md")[Coding Gym]\.

=== Autoevaluación

#pregunta([¿Qué es chunked prefill y qué compromiso ajusta `max_num_batched_tokens`?])[
  Trocear prefills largos para mezclarlos con decodes bajo un presupuesto fijo de tokens por iteración (Sarathi-Serve). Un
  presupuesto pequeño protege el ITL; uno grande mejora TTFT y throughput. vLLM V1 lo activa por defecto y prioriza los decodes.
]
#pregunta([¿Cómo identifica vLLM que dos peticiones comparten prefijo?])[
  Con un hash por bloque que incluye el hash del bloque padre, los tokens del bloque y extras (LoRA, imágenes, salt). Dos
  prompts con el mismo prefijo generan la misma cadena de hashes. Solo se cachean bloques llenos; los libres se expulsan LRU.
]
#pregunta([Tienes 8 réplicas y el hit rate de prefix cache es bajo pese a usar un system prompt común. ¿Por qué y cómo lo arreglas?])[
  El balanceador reparte aleatoriamente y cada réplica calienta su propia caché. Enruta por hash de prefijo o sesión con
  consistent hashing (p28) para que el mismo prefijo caiga en la misma réplica, con un límite de carga para no crear hot spots.
]
#pregunta([¿Cuándo desagregarías prefill y decode?])[
  Con SLAs estrictos y simultáneos de TTFT y TPOT, prompts largos y tráfico suficiente para llenar dos pools. Permite escalar y
  paralelizar cada fase por separado. Requiere red rápida para transferir KV y complica el scheduling; con tráfico bajo,
  chunked prefill en un pool único suele bastar.
]
#pregunta([¿Por qué `xxhash` en prefix caching puede ser un problema en un servicio multi-tenant?])[
  No es criptográfico: una colisión haría reutilizar KV de otro prefijo, con resultados incorrectos o fuga de información
  entre tenants. La doc de vLLM lo advierte; en multi-tenant usa `sha256` y `cache_salt` por tenant.
]

== Micro-lectura 5 · Métricas de latencia y dimensionado de réplicas por SLA (≈15 min)

=== Definiciones que te van a pedir con precisión

- *TTFT* (_time to first token_): llegada → primer token. Incluye cola + prefill.
- *TPOT* (_time per output token_) por petición: $"TPOT" = (E 2 E - T T F T)/(n_(o u t) - 1)$
  (`vllm:request_time_per_output_token_seconds`).
- *ITL* (_inter-token latency_): tiempo entre salidas consecutivas en streaming (`vllm:inter_token_latency_seconds`). Se
  aproxima al TPOT cuando cada salida trae un token; difiere con speculative decoding o salidas agrupadas.
- *E2E*: $E 2 E = T T F T + ( n_(o u t) - 1 ) dot T P O T$ (`vllm:e2e_request_latency_seconds`).

Fuente de las definiciones y nombres: #link("https://docs.vllm.ai/en/latest/design/metrics/")[vLLM metrics design]\. Métricas de
servidor que *explican* las de petición: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`.

```text
 llegada  inicio     1er tok              fin
   |--cola--|-prefill-|-d-|-d-|-d-|-d-|
   |<----- TTFT ----->|
                      |<- (n-1) x TPOT ->|
   |<------------------ E2E ------------>|
```

=== Medir antes de dimensionar

`vllm bench serve` genera carga y reporta percentiles: `--request-rate` (Poisson por defecto; `--burstiness` \< 1 la hace más
racheada), `--max-concurrency`, `--percentile-metrics ttft,tpot,itl,e2el`, `--metric-percentiles 50,90,99` y `--goodput ttft:500 tpot:50` (SLO en ms, definición de DistServe) (#link("https://docs.vllm.ai/en/latest/cli/bench/serve/")[vLLM bench serve]).
Mide con *tu* distribución de longitudes: la media engaña, el p99 decide.

=== Little's Law

En un sistema estable, la concurrencia media $L$ es la tasa de llegada $lambda$ por el tiempo en el sistema $W$
(#link("https://doi.org/10.1287/opre.9.3.383")[Little, 1961]):

$ L = lambda dot W $

=== Receta de dimensionado (ejemplo _ilustrativo_)

Supuestos (todos inventados para el ejemplo): Llama 3.1 8B BF16 en 1×H100 por réplica; tráfico $lambda = 20$ req/s;
\1.000 tokens de entrada y 250 de salida; SLA p99 TTFT ≤ 0,5 s y TPOT ≤ 40 ms. Un benchmark previo (hipotético) dice que una
réplica sostiene *64 peticiones concurrentes* cumpliendo ese SLA.

1. *Tiempo en sistema* en el peor caso aceptable: $W = 0","5 + 249 times 0","040 approx 10","5$ s.
2. *Concurrencia necesaria*: $L = 20 times 10","46 approx 209$ peticiones en vuelo.
3. *Réplicas brutas*: $⌈ 209 \/ 64 ⌉ = 4$.
4. *Margen* (objetivo 70 % de la capacidad medida para absorber ráfagas): $⌈ 209 \/ ( 64 times 0","7 ) ⌉ = 5$.
5. *N+1* para fallos y despliegues: *6 réplicas*.
6. *Comprobación de KV*: 64 secuencias × 1.250 tokens × 128 KiB ≈ 9,8 GiB, que cabe en la HBM libre (≈51 GB tras pesos y
   _overheads_ supuestos). Si no cupiera, el límite real sería la KV-cache, no el SLA.

```text
 lambda --> [LB cache-aware] --> réplica 1..N
   20 req/s        |              (64 conc. c/u)
                   v
 L = lambda x W = 209 -> N = 209/(64x0,7) -> 5 (+1)
```

Señales de que te has quedado corto: `vllm:num_requests_waiting` creciendo de forma sostenida, TTFT p99 subiendo (es cola, no
prefill) y preemptions. El autoescalado por *cola/concurrencia* reacciona mejor que por utilización de GPU, que en decode puede
parecer alta sin que haya margen.

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.2 · arnés de métricas TTFT/ITL con percentiles] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.1 · benchmarking reproducible]\. El dimensionado por SLA con Little's Law solo está en esta guía.

=== Autoevaluación

#pregunta([Define TTFT, TPOT e ITL. ¿Por qué pueden diferir TPOT e ITL?])[
  TTFT: llegada → primer token (cola + prefill). TPOT: (E2E − TTFT)/(n−1) por petición. ITL: hueco entre salidas
  consecutivas. Difieren cuando una salida agrupa varios tokens (speculative decoding) o cuando promedias por petición frente
  a por evento.
]
#pregunta([Te piden dimensionar un servicio: 20 req/s, 250 tokens de salida, TPOT 40 ms, TTFT 0,5 s. ¿Cómo lo planteas?])[
  Primero mido la capacidad de una réplica con `vllm bench serve` y mi distribución real (concurrencia máxima que cumple el SLA
  en p99). Luego Little: $L = lambda W approx 20 times 10","5 approx 209$. Réplicas = L / concurrencia por réplica, con
  margen (≈70 %) y N+1. Compruebo que la KV-cache soporta esa concurrencia.
]
#pregunta([El TTFT p99 se ha triplicado pero el TPOT está estable. ¿Qué miras primero?])[
  Cola: `vllm:num_requests_waiting` y `vllm:request_queue_time_seconds`. Si la cola crece, falta capacidad (escalar) o hay
  ráfagas. Si no, prompts más largos (histograma de `vllm:request_prompt_tokens`) o caída del hit rate de prefix cache.
]
#pregunta([¿Por qué no autoescalar por `GPU utilization`?])[
  En decode memory-bound la "utilización" puede marcar alto con poco trabajo útil y no refleja la cola ni la KV-cache. Mejor
  señales de saturación del servicio: peticiones en espera, concurrencia, TTFT p99 y ocupación de KV-cache.
]
#pregunta([¿Qué es goodput y por qué importa más que el throughput?])[
  Peticiones por segundo que *cumplen* el SLO (TTFT y TPOT), concepto de DistServe que `vllm bench serve --goodput` mide.
  Un sistema puede subir throughput a costa de violar latencias; el negocio cobra por respuestas útiles dentro del SLA.
]

== Fuentes

- Kwon et al., _Efficient Memory Management for LLM Serving with PagedAttention_ (SOSP 2023): #link("https://arxiv.org/abs/2309.06180")
- Yu et al., _Orca_ (OSDI 22): #link("https://www.usenix.org/conference/osdi22/presentation/yu")
- Agrawal et al., _Sarathi-Serve_: #link("https://arxiv.org/abs/2403.02310")
- Zhong et al., _DistServe_: #link("https://arxiv.org/abs/2401.09670")
- Patel et al., _Splitwise_: #link("https://arxiv.org/abs/2311.18677")
- Shazeer, _Multi-Query Attention_: #link("https://arxiv.org/abs/1911.02150")
- Ainslie et al., _GQA_: #link("https://arxiv.org/abs/2305.13245")
- DeepSeek-AI, _DeepSeek-V2_ (MLA): #link("https://arxiv.org/abs/2405.04434")
- Llama Team, _The Llama 3 Herd of Models_ (Tabla 3): #link("https://arxiv.org/abs/2407.21783")
- Zheng et al., _SGLang / RadixAttention_: #link("https://arxiv.org/abs/2312.07104")
- Williams, Waterman, Patterson, _Roofline_ (UCB TR 2008): #link("https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf")
- Little, _A Proof for the Queuing Formula L = λW_ (1961): #link("https://doi.org/10.1287/opre.9.3.383")
- NVIDIA H100 (ficha): #link("https://www.nvidia.com/en-us/data-center/h100/")
- NVIDIA, _Hopper Architecture In-Depth_: #link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")
- vLLM docs (consultadas 2026-11-29, rama `latest`): #link("https://docs.vllm.ai/en/latest/design/metrics/")[métricas (diseño)],
  #link("https://docs.vllm.ai/en/latest/usage/metrics/")[métricas (uso)], #link("https://docs.vllm.ai/en/latest/configuration/optimization/")[optimización],
  #link("https://docs.vllm.ai/en/latest/configuration/engine_args/")[engine args], #link("https://docs.vllm.ai/en/latest/design/prefix_caching/")[prefix caching],
  #link("https://docs.vllm.ai/en/latest/design/paged_attention/")[paged attention], #link("https://docs.vllm.ai/en/latest/cli/bench/serve/")[bench serve]
- vLLM, _V1 alpha release_ (blog): #link("https://blog.vllm.ai/2025/01/27/v1-alpha-release.html")
