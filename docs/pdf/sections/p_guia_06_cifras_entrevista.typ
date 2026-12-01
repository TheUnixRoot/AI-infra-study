#import "../theme.typ": *

= 06 · Números que todo AI Infra Engineer debe saberse

*Cómo usar esta guía.* 6 micro-lecturas de ≈15 min (≈90 min). Las cinco primeras son tablas para memorizar con su
procedencia; la sexta son ejercicios de servilleta *sin calculadora*. Convenciones: GB = $10^9$ B y GiB = $2^(30)$ B;
"dense" es el pico sin _sparsity_ 2:4 (las fichas de NVIDIA suelen dar el _sparse_, el doble); las cifras de sistema (DGX/HGX
de 8 GPUs) se dividen entre 8. Fuentes consultadas el *2026-11-29*; los precios son volátiles y los ejemplos con supuestos
inventados van marcados como _ilustrativos_. Las cuentas largas viven en las guías #web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[01],
#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[02] y #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[04]; aquí solo el número y la regla.

== Micro-lectura 1 · HBM y FLOPs por GPU (≈15 min)

#styled-table(
  columns: (1.2fr, 0.9fr, 1.1fr, 0.8fr),
  headers: ([GPU], [HBM], [Ancho de banda], [BF16 dense]),
  rows: (
    ([H100 SXM], [80 GB HBM3], [3,35 TB/s], [≈989 TFLOPS]),
    ([H200], [141 GB HBM3e], [4,8 TB/s], [≈989 TFLOPS]),
    ([B200 (por GPU)], [180 GB HBM3e], [8 TB/s], [2,25 PFLOPS]),
    ([Rubin (prelim.)], [288 GB HBM4], [22 TB/s], [4 PFLOPS]),
  ),
)

Procedencia:

- *H100 SXM*: 80 GB, 3,35 TB/s, 1.979 TFLOPS BF16 _con sparsity_ → 989 dense; FP8 3.958 sparse → 1.979 dense
  (#link("https://www.nvidia.com/en-us/data-center/h100/")[H100]; la sparsity "dobla" el rendimiento según
  #link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth]). HBM3: #link("https://arxiv.org/abs/2407.21783")[Llama 3], §3.3.1.
- *H200*: 141 GB HBM3e a 4,8 TB/s, "casi el doble de capacidad y 1,4× ancho de banda" que H100 (#link("https://www.nvidia.com/en-us/data-center/h200/")[H200]).
- *B200*: DGX B200 = 8 GPUs, 1.440 GB y 64 TB/s HBM3e → 180 GB y 8 TB/s por GPU
  (#link("https://www.nvidia.com/en-us/data-center/dgx-b200/")[DGX B200]). HGX B200: BF16 36 PFLOPS _sparse_ para 8 GPUs, "dense es la
  mitad" → 18/8 = 2,25 PFLOPS por GPU; FP8 72 sparse → 4,5 PFLOPS dense por GPU; FP4 72 dense → 9 PFLOPS por GPU
  (#link("https://www.nvidia.com/en-us/data-center/hgx/")[HGX]).
- *Rubin*: 288 GB HBM4, 22 TB/s, BF16 4 PFLOPS dense por GPU; especificación preliminar (#link("https://www.nvidia.com/en-us/data-center/hgx/")[HGX]).

=== Ridge points (roofline)

$ I^* = (P_("dense"))/(B W) $

#styled-table(
  columns: (0.6fr, 1.3fr, 1.3fr),
  headers: ([GPU], [BF16], [FP8]),
  rows: (
    ([H100], [≈295 FLOP/B], [≈591 FLOP/B]),
    ([H200], [≈206 FLOP/B], [≈412 FLOP/B]),
    ([B200], [≈281 FLOP/B], [≈563 FLOP/B]),
  ),
)

Regla: *decode con batch pequeño ≈ 1–2 FLOP/B* (memory-bound); *prefill de cientos de tokens* supera el ridge
(compute-bound). Detalle en la #web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[guía 01]\.

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b1-arquitectura-cuda/")[B1.1 · Roofline] (Curso 1).

=== Autoevaluación

#pregunta([HBM y ancho de banda de H100, H200 y B200, de memoria.])[
  H100 SXM: 80 GB, 3,35 TB/s. H200: 141 GB, 4,8 TB/s. B200: 180 GB, 8 TB/s por GPU (DGX B200: 1.440 GB y 64 TB/s para
  8). Truco: H200 ≈ 1,76× capacidad y 1,4× ancho de banda de H100; B200 ≈ 2,4× el ancho de banda de H100.
]
#pregunta([La ficha dice '1.979 TFLOPS BF16' para H100. ¿Qué número usas en un roofline?])[
  989 TFLOPS: la cifra de la ficha lleva asterisco _with sparsity_ (2:4), que dobla el rendimiento estándar. El ridge
  correcto es ≈295 FLOP/B, no ≈591.
]
#pregunta([¿Por qué H200 mejora el decode de un 70B frente a H100 si tiene los mismos FLOPs?])[
  Porque el decode está limitado por memoria: 4,8 frente a 3,35 TB/s es ≈1,43× más tokens/s de techo, y 141 GB dejan más
  sitio para KV-cache (más batch). Los FLOPs no son el cuello.
]

== Micro-lectura 2 · Interconexión: NVLink, PCIe, InfiniBand (≈15 min)

#styled-table(
  columns: (1.0fr, 1.0fr, 1.1fr),
  headers: ([Enlace], [Por GPU / puerto], [Nota]),
  rows: (
    ([NVLink 4 (H100)], [900 GB/s], [18 enlaces, bidir.]),
    ([NVLink 5 (B200)], [1.800 GB/s], [18 enlaces]),
    ([NVLink 6 (Rubin)], [3,0–3,6 TB/s], [preliminar]),
    ([PCIe Gen5 x16], [128 GB/s], [bidireccional]),
    ([PCIe Gen6 x16], [256 GB/s], [64 GT/s]),
    ([IB NDR], [400 Gb/s], [= 50 GB/s]),
    ([IB 800G (XDR)], [800 Gb/s], [= 100 GB/s]),
  ),
)

Procedencia: NVLink 4/5/6 (#link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink]; la página da 3.000 GB/s para la sexta
generación y la de #link("https://www.nvidia.com/en-us/data-center/hgx/")[HGX] 3,6 TB/s por GPU Rubin: ambas preliminares). NVLink 4 =
25 GB/s por enlace *y sentido* × 18 = *450 GB/s por sentido* (#link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth]).
PCIe Gen5 128 GB/s (#link("https://www.nvidia.com/en-us/data-center/h100/")[H100]), Gen6 256 GB/s (#link("https://pcisig.com/pci-express-6.0-specification")[PCI-SIG]).
NDR 400 Gb/s (#link("https://www.infinibandta.org/about-infiniband/")[IBTA]), 800 Gb/s en Quantum-X800
(#link("https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/")[Quantum-X800]; nombre XDR según la
#link("https://networking-docs.nvidia.com/connectx8hw/introduction")[doc de ConnectX-8]). DGX H100: 4 NVSwitch y 8 ConnectX-7 de 400 Gb/s
(#link("https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html")[DGX H100 UG]); NVL72: 72 GPUs en un dominio NVLink.

=== Conversiones que salvan entrevistas

$ 400 space "Gb/s" div 8 = 50 space "GB/s" wide 1 space "GB a 50 GB/s" = 20 space "ms" $

```text
 ancho de banda por GPU, por sentido (H100)
 HBM3        3.350 GB/s  ############## (x67)
 NVLink 4      450 GB/s  ##             (x9)
 PCIe Gen5      64 GB/s  |              (x1,3)
 NDR 400G       50 GB/s  |              (x1)
```

Regla: *HBM ≫ NVLink ≈ 9× red ≈ PCIe*. Por eso TP/EP dentro del nodo y DP/PP entre nodos
(#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[guía 02]). Cuidado con "bidireccional" frente a "por sentido" y con Gb frente a GB.

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4 · NVLink / InfiniBand / RoCEv2 y `nccl-tests`]\.

=== Autoevaluación

#pregunta([¿Cuántos GB/s son 400 Gb/s y cuánto tarda en cruzar 1 GB?])[
  50 GB/s; 1 GB tarda 20 ms en el mejor caso (sin protocolo ni congestión). 8 NICs de 400G por nodo = 400 GB/s por nodo.
]
#pregunta([NVLink 4 da '900 GB/s'. ¿Qué techo usas para un AllReduce?])[
  450 GB/s por sentido (18 enlaces × 25 GB/s). `busbw` de nccl-tests se compara con el cuello unidireccional; 900 es la
  suma de ambos sentidos.
]
#pregunta([Ordena por ancho de banda por GPU: PCIe Gen5, NVLink 4, HBM3, NDR.])[
  HBM3 (3,35 TB/s) > NVLink 4 (450 GB/s/sentido) > PCIe Gen5 x16 (≈64 GB/s/sentido) > NDR (50 GB/s).
]

== Micro-lectura 3 · Modelos: pesos, KV-cache y FLOPs (≈15 min)

=== Pesos de Llama 3.1 (parámetros nominales, solo pesos)

#styled-table(
  columns: (1.0fr, 1.0fr, 1.0fr, 1.1fr),
  headers: ([Modelo], [BF16], [FP8], [INT4]),
  rows: (
    ([8B], [16 GB], [8 GB], [4 GB]),
    ([70B], [140 GB], [70 GB], [35 GB]),
    ([405B], [810 GB], [405 GB], [≈203 GB]),
  ),
)

Cuenta: parámetros × bytes por parámetro (2 / 1 / 0,5). Los recuentos exactos son algo mayores que el nombre: trátalo como orden
de magnitud. Consecuencias (solo pesos, sin KV ni activaciones): un 70B en BF16 necesita ≥2 H100; un 405B en BF16 no cabe en
8×H100 (640 GB) pero sí en FP8 con ≈235 GB libres para KV y activaciones.

=== KV-cache por token (BF16, GQA con 8 cabezas KV)

$ 2 dot L dot n_(k v) dot d_(h e a d) dot 2 space "B" $

#styled-table(
  columns: (0.8fr, 0.7fr, 1.1fr, 1.5fr),
  headers: ([Modelo], [Capas], [KV/token], [128K tokens]),
  rows: (
    ([8B], [32], [128 KiB], [16 GiB]),
    ([70B], [80], [320 KiB], [40 GiB]),
    ([405B], [126], [504 KiB], [63 GiB]),
  ),
)

Hiperparámetros de la Tabla 3 de #link("https://arxiv.org/abs/2407.21783")[Llama 3] ($d_(h e a d) = 128$). Con KV en FP8, la mitad.
Derivación completa en la #web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[guía 01] y en el lab #web-link("b2_1_kv_cache/README.md")[`b2_1_kv_cache/`]\.

=== FLOPs

- *Inferencia*: ≈ $2 N$ FLOP por token (densos).
- *Entrenamiento*: ≈ $6 N$ FLOP por token (forward $2 N$ + backward $4 N$) (#link("https://arxiv.org/abs/2001.08361")[Kaplan et al.]).
  Comprobación: $6 times 405 times 10^9 times 15","6 times 10^(12) approx 3","8 times 10^(25)$ FLOP, exactamente el presupuesto
  que declara Meta para Llama 3 405B (405B parámetros, 15,6T tokens) (#link("https://arxiv.org/abs/2407.21783")[Llama 3]).
- *Memoria de entrenamiento*: ≈16 B/parámetro en model states con Adam mixto (#link("https://arxiv.org/abs/1910.02054")[ZeRO]).
- *MFU real*: Llama 3 405B obtuvo *38–43 %* BF16 MFU (≈380–430 TFLOPS/GPU en H100) (Llama 3, Tabla 4).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b2-motores-kv-cache/")[B2.1 · Aritmética del KV-Cache] ·
#link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.3 · MFU con Megatron-LM]\.

=== Autoevaluación

#pregunta([¿Cuántas H100 necesitas como mínimo para los pesos de Llama 3.1 70B en BF16? ¿Y en la práctica?])[
  140 GB de pesos → 2 H100 como mínimo físico. En la práctica 4 (TP=4) para dejar sitio a KV-cache y activaciones y tener
  un batch útil; o 2 con FP8 en pesos (70 GB) y KV en FP8.
]
#pregunta([KV-cache por token de Llama 3.1 70B y cuánto ocupan 32 usuarios con 8K de contexto.])[
  320 KiB/token en BF16. 32 × 8.192 × 320 KiB = 80 GiB: una H100 entera solo de KV.
]
#pregunta([Estima los FLOPs para entrenar un 8B con 15T tokens.])[
  $6 times 8 times 10^9 times 15 times 10^(12) = 7","2 times 10^(23)$ FLOP. Con 1.024 H100 al 40 % de MFU (≈396
  TFLOPS efectivos) son ≈20 días (_ilustrativo_).
]

== Micro-lectura 4 · Latencias, almacenamiento y fiabilidad (≈15 min)

=== Latencias "clásicas" (orden de magnitud)

Tabla de Peter Norvig (#link("https://norvig.com/21-days.html")[Teach Yourself Programming in Ten Years]); hardware de hace años, úsala
solo como *escala relativa*:

#styled-table(
  columns: (1.7fr, 0.6fr),
  headers: ([Operación], [Tiempo]),
  rows: (
    ([L1 cache], [0,5 ns]),
    ([L2 cache], [7 ns]),
    ([mutex lock/unlock], [25 ns]),
    ([memoria principal], [100 ns]),
    ([1 MB secuencial de RAM], [250 µs]),
    ([seek de disco], [8 ms]),
    ([1 MB secuencial de disco], [20 ms]),
    ([paquete EE. UU.–Europa ida y vuelta], [150 ms]),
  ),
)

=== Almacenamiento y datos

- *S3*: ≥3.500 PUT/COPY/POST/DELETE y 11.000 GET/HEAD por segundo *por prefijo particionado*
  (#link("https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html")[S3 performance]). *S3 Express One Zone*:
  latencia de un solo dígito de milisegundos (#link("https://docs.aws.amazon.com/AmazonS3/latest/userguide/directory-bucket-high-performance.html")[S3 Express]).
- *Llama 3*: almacenamiento Tectonic de 240 PB, *2 TB/s sostenidos y 7 TB/s pico*; checkpoints de *1 MB a 4 GB por GPU*
  (#link("https://arxiv.org/abs/2407.21783")[Llama 3], §3.3.1).
- *Cargar pesos* de 140 GB (_ilustrativo_): a 2 GB/s son 70 s; a 10 GB/s, 14 s. El _cold start_ de inferencia es una cuenta de
  ancho de banda de almacenamiento (#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]).

=== Fiabilidad

- Llama 3 405B, 16K H100, 54 días: *419 interrupciones inesperadas* (≈1 cada 3 h), ≈78 % hardware, 30,1 % GPU defectuosa y
  17,2 % HBM3; >90 % de tiempo efectivo de entrenamiento (#link("https://arxiv.org/abs/2407.21783")[Llama 3], §3.3.4).
- `dcgmi diag -r 3` en 8 GPUs Hopper: *\< 35 min*; `-r 4`: *\< 2,25 h* (#link("https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html")[DCGM Diagnostics]).
- Linux: TIME\_WAIT 60 s; `somaxconn` 4096 por defecto (#web-link("ai_infra_bootcamp/00_study_guides_mobile/05_linux_networking_sre_cheatsheet.md")[guía 05]).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.2 · Cluster acceptance] · la
#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03] para XID y stragglers.

=== Autoevaluación

#pregunta([¿Cuántas interrupciones al día esperas en un entrenamiento de 16K GPUs?])[
  Con los datos de Llama 3: 419 en 54 días ≈ 7,8 al día, una cada ≈3 h, mayoritariamente hardware (GPU y HBM).
]
#pregunta([¿Cuánto tarda en arrancar una réplica que carga 140 GB de pesos desde almacenamiento a 2 GB/s?])[
  ≈70 s solo de lectura, más inicialización y captura de CUDA graphs. Para bajar: caché en NVMe local, formatos mapeables
  (safetensors), streaming en paralelo o pesos FP8 (la mitad de bytes).
]
#pregunta([¿Qué límite de S3 tienes que conocer para checkpoints de miles de ranks?])[
  Los límites por prefijo particionado (≥3.500 escrituras/s y 11.000 lecturas/s): repartir claves entre muchos prefijos
  (p. ej. uno por rank) y evitar picos sobre prefijos fríos, que devuelven 503 mientras S3 particiona.
]

== Micro-lectura 5 · Costes: GPU-hora, tokens y entrenamientos (≈15 min)

=== Precios públicos de lista (consulta 2026-11-29)

#styled-table(
  columns: (0.6fr, 1.3fr, 1.3fr),
  headers: ([GPU], [Nebius on-demand], [Lambda on-demand]),
  rows: (
    ([H100], [4,50 USD/h], [4,59 USD/h]),
    ([H200], [5,40 USD/h], [—]),
    ([B200], [8,50 USD/h], [7,69 USD/h]),
  ),
)

Precio por GPU-hora en #link("https://nebius.com/prices")[Nebius prices] (instancias HGX; _preemptible_ desde 0,79–0,99 USD/h, dinámico) y
#link("https://lambda.com/pricing")[Lambda pricing] (instancias HGX bajo demanda, más impuestos). Los contratos reservados y los mercados _spot_
cambian estas cifras de forma notable: en una entrevista di "*orden de 2–5 USD por GPU-hora de H100 según compromiso*" y
justifica con la fuente que tengas.

=== Coste por millón de tokens (servilleta, _ilustrativo_)

$ "USD por 1M tokens" = ("USD/h")/("tokens/s" times 3600) times 10^6 $

A 4,50 USD/h: si la GPU sirve 500 tok/s agregados → *2,50 USD/1M*; 2.500 tok/s → *0,50*; 10.000 tok/s → *0,125*. El
throughput agregado (batch grande) es la palanca: por eso continuous batching y KV-cache eficiente son decisiones de negocio.

=== Coste de un entrenamiento (servilleta, _ilustrativo_)

Llama 3 405B: $3","8 times 10^(25)$ FLOP / 400 TFLOPS efectivos por GPU ≈ *26 M de GPU-horas* (≈67 días con 16.384 GPUs a
ese ritmo constante, sin contar fallos). A 2 USD/GPU-h serían ≈53 M USD; a 4,5, ≈118 M USD. Solo cómputo: sin datos,
personal, almacenamiento, red ni experimentos previos.

```text
 GPU-h = FLOP / (MFU x pico x 3600)
 coste = GPU-h x precio
 días  = GPU-h / (nº GPUs x 24)
```

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/")[Playbook Maestro, matriz de alquiler (Nebius/Scaleway)]
(sección 1.3).

=== Autoevaluación

#pregunta([Una H100 cuesta 4,5 USD/h y sirve 2.500 tok/s. ¿Coste por millón de tokens?])[
  \2.500 × 3.600 = 9 M tokens/h; 4,5 / 9 = 0,50 USD por millón. Si el batch baja y sirves 500 tok/s, sube a 2,50 USD.
]
#pregunta([Estima el coste de cómputo de entrenar un 70B con 15T tokens.])[
  $6 times 70 times 10^9 times 15 times 10^(12) = 6","3 times 10^(24)$ FLOP. A 400 TFLOPS efectivos por GPU:
  $6","3 times 10^(24) \/ 4 times 10^(14) approx 1","6 times 10^(10)$ GPU-segundos ≈ 4,4 M GPU-h. A 2–4,5 USD/h: ≈9–20 M USD (_ilustrativo_).
]
#pregunta([¿Por qué los precios de GPU-hora de una entrevista deben ir siempre con fecha y fuente?])[
  Cambian cada trimestre y dependen de compromiso (on-demand, reservado, spot), región y volumen. Una cifra sin fecha ni
  fuente es una opinión; mejor razonar con rangos y mostrar cómo cambia la conclusión.
]

== Micro-lectura 6 · Ejercicios de servilleta (sin calculadora) (≈15 min)

Resuélvelos en voz alta en \< 2 min cada uno. Todos los supuestos son _ilustrativos_.

*E1.* Techo de decode, batch 1, Llama 3.1 8B BF16 en una H100.

*E2.* ¿Cuántas secuencias de 4K tokens caben en la KV-cache de un 8B BF16 en una H100 si quedan 50 GB libres?

*E3.* AllReduce de 16 GB de gradientes en 8 GPUs con busbw 360 GB/s.

*E4.* Checkpoint de 1,12 TB a 100 GB/s agregados. ¿Y el intervalo óptimo si el job falla cada 3 h y el guardado bloquea 60 s?

*E5.* Prefill de 2.000 tokens de un 8B en una H100 al 50 % de MFU.

*E6.* 20 req/s, 10 s de E2E por petición, una réplica aguanta 64 concurrentes. ¿Réplicas con 70 % de objetivo y N+1?

*Dónde se profundiza:* E1, E2 y E5 en la #web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[guía 01] y el lab #web-link("b2_1_kv_cache/README.md")[`b2_1_kv_cache/`]; E3 en #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4]; E4 en la #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]; E6 en la micro-lectura 5 de la guía 01.

=== Autoevaluación

#pregunta([E1 · Techo de decode, 8B BF16, H100, batch 1.])[
  Pesos 16 GB; 3,35 TB/s / 16 GB ≈ 210 tok/s como techo (por encima de lo alcanzable). En FP8, ≈420.
]
#pregunta([E2 · Secuencias de 4K en 50 GB de KV para un 8B.])[
  128 KiB/token × 4.096 = 512 MiB por secuencia (0,54 GB). 50 / 0,54 ≈ 93 secuencias. Con KV en FP8, ≈186.
]
#pregunta([E3 · AllReduce de 16 GB en 8 GPUs con busbw 360 GB/s.])[
  $t = 2 ( n - 1 ) \/ n dot S \/ "busbw" = 1","75 times 16 \/ 360 approx 0","078$ s ≈ 78 ms. Hay que solaparlo con el backward.
]
#pregunta([E4 · Checkpoint de 1,12 TB y su intervalo.])[
  1,12 TB / 100 GB/s ≈ 11 s de escritura. Young: $sqrt(2 dot 60 dot 10.800) approx 1.140$ s ≈ 19 min entre
  checkpoints; con guardado asíncrono (bloqueo \~5 s), ≈5–6 min.
]
#pregunta([E5 · Prefill de 2.000 tokens, 8B, H100 al 50 % MFU.])[
  $2 N dot P = 2 times 8 times 10^9 times 2.000 = 3","2 times 10^(13)$ FLOP; a ≈495 TFLOPS efectivos ≈ 65 ms de TTFT de
  cómputo (más cola y red).
]
#pregunta([E6 · Réplicas para 20 req/s y 10 s de E2E.])[
  Little: $L = 20 times 10 = 200$ concurrentes. 200 / (64 × 0,7) ≈ 4,5 → 5 réplicas, +1 por N+1 = 6.
]

== Fuentes

- NVIDIA: #link("https://www.nvidia.com/en-us/data-center/h100/")[H100], #link("https://www.nvidia.com/en-us/data-center/h200/")[H200], #link("https://www.nvidia.com/en-us/data-center/dgx-b200/")[DGX B200], #link("https://www.nvidia.com/en-us/data-center/hgx/")[HGX (B200/B300/Rubin)], #link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink], #link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth], #link("https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html")[DGX H100 User Guide], #link("https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/")[Quantum-X800], #link("https://networking-docs.nvidia.com/connectx8hw/introduction")[ConnectX-8], #link("https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html")[DCGM Diagnostics]
- PCI-SIG, #link("https://pcisig.com/pci-express-6.0-specification")[PCIe 6.0] · IBTA, #link("https://www.infinibandta.org/about-infiniband/")[About InfiniBand]
- Llama Team, _The Llama 3 Herd of Models_: #link("https://arxiv.org/abs/2407.21783") · Kaplan et al., _Scaling Laws for Neural Language Models_: #link("https://arxiv.org/abs/2001.08361") · Rajbhandari et al., _ZeRO_: #link("https://arxiv.org/abs/1910.02054")
- Peter Norvig, _Teach Yourself Programming in Ten Years_ (tabla de latencias): #link("https://norvig.com/21-days.html")
- AWS: #link("https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html")[S3 performance], #link("https://docs.aws.amazon.com/AmazonS3/latest/userguide/directory-bucket-high-performance.html")[S3 Express One Zone]
- Precios (consulta 2026-11-29): #link("https://nebius.com/prices")[Nebius], #link("https://lambda.com/pricing")[Lambda]
- Young, _A first order approximation to the optimum checkpoint interval_ (CACM 1974): #link("https://doi.org/10.1145/361147.361115") · Little (1961): #link("https://doi.org/10.1287/opre.9.3.383")
