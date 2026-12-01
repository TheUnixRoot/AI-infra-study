#import "../theme.typ": *

= 02 · Paralelismo distribuido y NCCL

*Cómo usar esta guía.* 5 micro-lecturas de ≈15 min (≈75 min). Es una síntesis quirúrgica al estilo del
#link("https://huggingface.co/spaces/nanotron/ultrascale-playbook")[Ultra-Scale Playbook] de Hugging Face: qué parte el modelo, qué
colectiva usa cada estrategia y por qué la topología física decide. Responde en voz alta antes de desplegar cada respuesta.
Las cifras de hardware llevan su fuente al lado; los tiempos de ejemplo son _ilustrativos_. Repaso de cifras:
#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06]\. Diagnóstico de nodos lentos: #web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03]\.

== Micro-lectura 1 · Memoria del entrenamiento, DP y ZeRO/FSDP (≈15 min)

=== ¿Qué ocupa memoria al entrenar?

Con entrenamiento en precisión mixta y Adam, cada parámetro cuesta *16 bytes* de "model states": 2 B de pesos FP16/BF16, 2 B de
gradientes y $K = 12$ B de estado del optimizador (copia FP32 de pesos, momento y varianza) (#link("https://arxiv.org/abs/1910.02054")[ZeRO, Rajbhandari et al.]).
A eso se suman activaciones, buffers temporales y fragmentación ("residual states").

$ M_("model states") = ( 2 + 2 + K ) thin Psi = 16 thin Psi quad ( Psi = "nº de parámetros" ) $

Un 70B necesitaría ≈1,12 TB solo en model states: no cabe en ninguna GPU. De ahí el paralelismo.

=== Data Parallelism (DP)

Cada GPU tiene una *réplica completa* y procesa un trozo distinto del batch; tras el backward se promedian gradientes con
*AllReduce*. Escala el throughput, *no* la memoria. Truco estándar: solapar el AllReduce por _buckets_ con el backward.

=== ZeRO: quitar la redundancia del DP

ZeRO-DP particiona los model states entre las $N_d$ réplicas (#link("https://arxiv.org/abs/1910.02054")[ZeRO]; nomenclatura del
#link("https://huggingface.co/spaces/nanotron/ultrascale-playbook")[Ultra-Scale Playbook]):

#styled-table(
  columns: (0.6fr, 0.9fr, 1.6fr),
  headers: ([Etapa], [Qué se parte], [Memoria/GPU]),
  rows: (
    ([DP], [nada], [$16 Psi$]),
    ([ZeRO-1], [optimizador], [$4 Psi + 12 Psi \/ N_d$]),
    ([ZeRO-2], [+ gradientes], [$2 Psi + 14 Psi \/ N_d$]),
    ([ZeRO-3], [+ parámetros], [$16 Psi \/ N_d$]),
  ),
)

Ejemplo del paper (7,5B, $N_d = 64$): 120 GB → 31,4 → 16,6 → 1,88 GB por GPU. ZeRO-1 y ZeRO-2 mantienen el *mismo volumen de
comunicación* que DP; ZeRO-3 añade ≈*50 %* (#link("https://arxiv.org/abs/1910.02054")[ZeRO]).

Cambio de colectivas (Ultra-Scale Playbook): en ZeRO-1/2 el AllReduce de gradientes se convierte en *ReduceScatter* y, tras el
paso del optimizador, un *AllGather* de parámetros. En ZeRO-3 hay AllGather de pesos *por capa* en forward y backward, que
se oculta con _prefetching_ de la capa siguiente.

```text
 ZeRO-3, una capa, 4 GPUs (cada una guarda 1/4)
 GPU0 [w0]  GPU1 [w1]  GPU2 [w2]  GPU3 [w3]
     \_________ AllGather _________/
         capa completa en cada GPU
         -> forward -> se libera
 backward: AllGather (pesos) + ReduceScatter (grads)
```

=== FSDP

FSDP es la implementación nativa de PyTorch de ZeRO-3. La API actual *FSDP2* (`fully_shard`) representa cada parámetro como un
`DTensor` partido en la dimensión 0; `reshard_after_forward=True` libera los pesos tras el forward y vuelve a hacer AllGather en
el backward (menos memoria, más comunicación); con un entero, re-particiona a un _world size_ menor, p. ej. el del nodo
(#link("https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html")[PyTorch `fully_shard`]; #link("https://arxiv.org/abs/2304.11277")[paper FSDP]).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.1 · Paralelismo (DP, TP, PP, CP, FSDP) y colectivas NCCL] (Curso 1).

=== Autoevaluación

#pregunta([¿Por qué Adam en precisión mixta cuesta 16 bytes por parámetro?])[
  2 B de pesos FP16/BF16 + 2 B de gradientes + 12 B de estado FP32 del optimizador (copia maestra de pesos, primer y segundo
  momento). Es la cuenta del paper de ZeRO ($K = 12$). Las activaciones van aparte.
]
#pregunta([Diferencia entre ZeRO-1, ZeRO-2 y ZeRO-3 en memoria y comunicación.])[
  ZeRO-1 parte el optimizador, ZeRO-2 además los gradientes, ZeRO-3 además los parámetros. 1 y 2 conservan el volumen de
  comunicación de DP (ReduceScatter + AllGather en vez de AllReduce); ZeRO-3 añade ≈50 % porque hay que reunir los pesos
  capa a capa en forward y backward.
]
#pregunta([Calcula la memoria de model states por GPU de un 8B con ZeRO-2 y 8 GPUs.])[
  $2 Psi + 14 Psi \/ 8 = 16 + 14 = 30$ GB (con $Psi = 8 times 10^9$). Sin ZeRO serían 128 GB; con ZeRO-3, 16 GB. Faltan las
  activaciones.
]
#pregunta([¿Qué hace `reshard_after_forward` en FSDP2 y cuándo lo pondrías a un entero?])[
  Controla si los parámetros se liberan tras el forward (True: menos memoria, otro AllGather en backward) o se mantienen
  (False). Con un entero se re-particiona a un grupo más pequeño (p. ej. 8 GPUs del nodo) para que el AllGather del backward
  vaya por NVLink y no por la red entre nodos.
]

== Micro-lectura 2 · TP, PP, EP (y CP): partir el modelo (≈15 min)

=== Tensor Parallelism (TP)

Megatron parte las matrices de cada capa: la primera GEMM del MLP por *columnas*, la segunda por *filas*, igual en atención;
así cada bloque necesita solo un par de AllReduce (#link("https://arxiv.org/abs/1909.08053")[Megatron-LM, 2019]). Con TP "vanilla" hay
*dos AllReduce por bloque transformer en el forward*, en el camino crítico; con sequence parallelism pasan a AllGather +
ReduceScatter (#link("https://huggingface.co/spaces/nanotron/ultrascale-playbook")[Ultra-Scale Playbook]).

```text
 Y = GeLU(X·A)·B    TP=2
 A = [A1 | A2] (columnas)   B = [B1 ; B2] (filas)
 GPU0: Z1 = GeLU(X·A1)·B1
 GPU1: Z2 = GeLU(X·A2)·B2
 Y = AllReduce(Z1 + Z2)   <- en el camino crítico
```

Regla de oro (Megatron, _Takeaway \#1_): TP *hasta el tamaño del servidor* (p. ej. 8 GPUs con NVLink) y PP para escalar entre
servidores (#link("https://arxiv.org/abs/2104.04473")[Narayanan et al., 2021]).

=== Pipeline Parallelism (PP)

Se reparten *capas* en $p$ etapas; entre etapas viajan *activaciones* (Send/Recv punto a punto). El batch se trocea en $m$
micro-batches. El *bubble* (tiempo ocioso de llenado y vaciado) con el esquema de GPipe es:

$ (t_("bubble"))/(t_("ideal")) = (p - 1)/(m) $

(#link("https://arxiv.org/abs/2104.04473")[Narayanan et al., 2021]; #link("https://arxiv.org/abs/1811.06965")[GPipe]). Con $p = 8 , m = 8$ el bubble es
el 87,5 % del tiempo ideal; con $m = 64$, ≈11 %. *1F1B* (PipeDream-Flush) alterna un forward y un backward y limita los
micro-batches en vuelo (menos memoria de activaciones, mismo bubble) (#link("https://arxiv.org/abs/2006.09503")[PipeDream-2BW/Flush]);
el esquema *interleaved* asigna varias etapas por GPU y reduce el bubble a cambio de más comunicación.

```text
 GPipe p=4, m=4 (F=forward, B=backward, .=bubble)
 G0 F1F2F3F4 . . . . . .B4B3B2B1
 G1 . F1F2F3F4 . . . .B4B3B2B1 .
 G2 . . F1F2F3F4 . .B4B3B2B1 . .
 G3 . . . F1F2F3F4B4B3B2B1 . . .
```

=== Expert Parallelism (EP) y MoE

En un MoE cada token se enruta a $k$ expertos (Mixtral: 8 expertos, top-2 (#link("https://arxiv.org/abs/2401.04088")[Mixtral]);
DeepSeek-V3: 256 expertos enrutados, 8 por token (#link("https://arxiv.org/abs/2412.19437")[DeepSeek-V3])). EP coloca expertos en GPUs
distintas y mueve *tokens* con *AlltoAll* (dispatch) y otro AlltoAll de vuelta (combine) (#link("https://arxiv.org/abs/2006.16668")[GShard];
#link("https://arxiv.org/abs/2101.03961")[Switch]). DeepSeek-V3 limita cada token a *como máximo 4 nodos* para contener ese tráfico
(citado en el Ultra-Scale Playbook).

=== Combinar (la "4D/5D")

Llama 3 405B se entrenó con *TP=8, PP=16, DP=128* (16.384 H100, 8K de secuencia), BF16 MFU 38–43 %; para 128K de contexto
añadieron *CP=16* (#link("https://arxiv.org/abs/2407.21783")[Llama 3, Tabla 4]). El orden típico, de más a menos ancho de banda:

```text
 más comunicación, camino crítico -> menos
 TP (NVLink, intra-nodo)
  -> CP / EP (AlltoAll; mejor intra-nodo)
   -> PP (Send/Recv de activaciones)
    -> DP/ZeRO (gradientes, solapable)
```

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.1 · Paralelismo] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.2 · MoE y Wide EP] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.3 · Megatron-LM y MFU]\.

=== Autoevaluación

#pregunta([¿Por qué TP se queda dentro del nodo?])[
  Sus AllReduce están en el camino crítico de cada capa (dos por bloque en el forward) y no se solapan bien con cómputo.
  Necesitan el ancho de banda de NVLink/NVSwitch; cruzar a la red entre nodos (≈9× menos por GPU con NDR frente a NVLink 4)
  hunde el rendimiento.
]
#pregunta([Calcula el bubble de un pipeline de 8 etapas con 32 micro-batches. ¿Cómo lo reduces?])[
  $( p - 1 ) \/ m = 7 \/ 32 approx 22$ % del tiempo ideal. Se reduce con más micro-batches (sube memoria de activaciones o batch
  global), con el esquema interleaved (más comunicación) o con menos etapas (más TP/DP).
]
#pregunta([¿Qué colectiva domina en EP y por qué es delicada en la red?])[
  AlltoAll (dispatch y combine de tokens). Cada GPU habla con todas: tráfico denso, desequilibrado si el router concentra
  tokens, sensible a la bisección de la red y a colisiones ECMP. Por eso se limita el número de nodos por token y se
  prefiere EP dentro del dominio NVLink.
]
#pregunta([¿PP o ZeRO-3 para la dimensión entre nodos?])[
  Ambos parten el modelo en profundidad: ZeRO-3 mueve *pesos* (AllGather, solapable con prefetching; prefiere micro-batch
  y secuencia grandes), PP mueve *activaciones* (poco volumen, pero bubble; prefiere mucha acumulación de gradientes).
  Rara vez se combinan; ZeRO-1 + PP sí es habitual (DeepSeek-V3).
]

== Micro-lectura 3 · Colectivas NCCL y algoritmos: Ring, Tree, PAT, NVLS (≈15 min)

=== Las cinco que debes dibujar

Definiciones de la #link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html")[doc de NCCL]
(NCCL 2.32 en la consulta):

```text
 AllReduce:     a b c d  -> todos tienen a+b+c+d
 ReduceScatter: a b c d  -> rank i tiene trozo i
                            de (a+b+c+d)
 AllGather:     a b c d  -> todos tienen [a,b,c,d]
 Broadcast:     root a   -> todos tienen a
 AlltoAll:      rank i manda su trozo j al rank j
```

Identidad clave (doc NCCL): *ReduceScatter + AllGather = AllReduce*, y Reduce + Broadcast también equivale a AllReduce.

#styled-table(
  columns: (0.6fr, 1.4fr),
  headers: ([Estrategia], [Colectiva principal]),
  rows: (
    ([DP], [AllReduce (grads)]),
    ([ZeRO / FSDP], [ReduceScatter + AllGather]),
    ([TP], [AllReduce (o AG + RS con SP)]),
    ([PP], [Send/Recv]),
    ([EP], [AlltoAll]),
  ),
)

=== Ring AllReduce

Con $n$ GPUs en anillo y un buffer de $S$ bytes: un ReduceScatter de $n - 1$ pasos y un AllGather de $n - 1$ pasos, enviando $S \/ n$
en cada uno. Cada GPU envía $2 ( n - 1 ) \/ n dot S$ bytes, casi independiente de $n$: *ancho de banda óptimo*, pero
*latencia lineal* en $n$.

$ t_("ring") approx 2 ( n - 1 ) thin alpha + (2 ( n - 1 ))/(n) dot (S)/(B) $

($alpha$ = latencia por paso, $B$ = ancho de banda por enlace.) El término de ancho de banda es exactamente la cota de
#link("https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md")[nccl-tests PERFORMANCE.md]\.

=== Tree, PAT y NVLS

- *Double binary tree* (NCCL 2.4): ancho de banda completo y *latencia logarítmica*; NVIDIA midió hasta 180× menos latencia
  a 24.576 GPUs frente a ring (#link("https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/")[blog NCCL 2.4]).
- *PAT* (NCCL 2.23): variante de Bruck para AllGather y ReduceScatter, escalado logarítmico para mensajes pequeños y medianos;
  inicialmente solo con *1 GPU por nodo*, el caso típico de la dimensión DP cuando TP ocupa el nodo
  (#link("https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/")[blog NCCL 2.23]).
- *NVLS / NVLSTree* (2.17+/2.18+): _offload_ de la reducción a *NVLink SHARP* en el NVSwitch (Hopper/NVLink 4 y posteriores); *CollNet* delega la
  colectiva en la red mediante un plugin (#link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[NCCL env]), p. ej.
  con el _In-Network Computing_ SHARP de los switches InfiniBand (#link("https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/")[Quantum-X800]).

`NCCL_ALGO` permite forzar o excluir algoritmos (Ring, Tree, CollnetDirect, CollnetChain, NVLS, NVLSTree, PAT) y `NCCL_PROTO`
los protocolos (LL, LL128, Simple); por defecto NCCL elige según topología. La doc *desaconseja* tocar `NCCL_PROTO` salvo para
descartar un bug: activar LL128 donde no se soporta puede corromper datos (#link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[NCCL env]).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.1 · colectivas por estrategia] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4 · nccl-tests]\.

=== Autoevaluación

#pregunta([Dibuja ReduceScatter y AllGather y explica por qué juntos son un AllReduce.])[
  ReduceScatter: cada rank acaba con un trozo distinto de la suma. AllGather: cada rank difunde su trozo y todos reciben el
  vector completo. Encadenados, todos tienen la suma completa = AllReduce. Es justo lo que hace un ring AllReduce, y lo que
  ZeRO/FSDP separan en el tiempo.
]
#pregunta([¿Por qué ring es óptimo en ancho de banda pero malo a gran escala?])[
  Cada GPU envía $2 ( n - 1 ) \/ n dot S$ bytes, cerca del mínimo teórico, pero hace $2 ( n - 1 )$ pasos secuenciales: la latencia
  crece lineal con $n$. Con miles de GPUs y mensajes pequeños domina la latencia; tree o PAT dan $O ( log n )$ pasos.
]
#pregunta([¿Qué son NVLS y CollNet?])[
  Algoritmos que hacen la reducción *en la red*: NVLS en el NVSwitch (NVLink SHARP), CollNet mediante un plugin de red
  (p. ej. SHARP en switches InfiniBand). Los datos se reducen una vez en el switch en lugar de dar vueltas por las GPUs.
]
#pregunta([Un compañero pone `NCCL_PROTO=LL128` para 'ir más rápido'. ¿Qué le dices?])[
  Que la doc lo desaconseja: NCCL ya elige protocolo por tamaño y plataforma, y forzar LL128 donde no está soportado puede
  corromper datos. Solo se toca para *desactivar* un protocolo sospechoso de bug.
]

== Micro-lectura 4 · `algbw` vs `busbw`: leer nccl-tests sin hacer el ridículo (≈15 min)

=== Las dos columnas

#link("https://github.com/NVIDIA/nccl-tests")[nccl-tests] informa tiempo, `algbw` y `busbw`
(#link("https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md")[PERFORMANCE.md]):

$ "algbw" = (S)/(t) wide "busbw" = "algbw" times f ( n ) $

#styled-table(
  columns: (1.1fr, 0.9fr),
  headers: ([Colectiva], [Factor $f ( n )$]),
  rows: (
    ([AllReduce], [$2 ( n - 1 ) \/ n$]),
    ([ReduceScatter], [$( n - 1 ) \/ n$]),
    ([AllGather], [$( n - 1 ) \/ n$]),
    ([AlltoAll], [$( n - 1 ) \/ n$]),
    ([Broadcast, Reduce], [$1$]),
  ),
)

- `algbw` sirve para estimar cuánto tarda *tu* operación ($t = S \/ "algbw"$), pero *baja* al aumentar $n$.
- `busbw` corrige ese efecto y se compara con el *pico del cuello de botella del hardware* (NVLink, PCIe o red), con
  independencia del número de ranks. Es la cifra para comparar clústeres.

*Ejemplo (_ilustrativo_):* AllReduce de $S = 8$ GB en 8 GPUs en 40 ms → algbw = 200 GB/s, busbw = $200 times 1","75$ =
350 GB/s. Con NVLink 4 (25 GB/s por enlace y sentido × 18 enlaces = 450 GB/s por sentido, según
#link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth]) estarías en ≈78 % del pico unidireccional.

=== Cómo se lanza

```bash
# 1 nodo, 8 GPUs, de 8 B a 128 MiB doblando
./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
# 8 nodos x 8 GPUs con MPI
mpirun -np 64 -N 8 ./build/all_reduce_perf \
  -b 8 -e 8G -f 2 -g 1
```

(Ejemplos del #link("https://github.com/NVIDIA/nccl-tests")[README de nccl-tests]\.) Lectura de la curva:

```text
 busbw
   ^             ______________ meseta ~ pico HW
   |           /
   |         /   zona de ancho de banda
   |      __/
   |  ___/  zona de latencia (mensajes pequeños)
   +-------------------------------> tamaño
     8B      1MB      64MB      8GB
```

=== Diagnóstico rápido

- *Meseta baja en todo el rango* → ruta equivocada: ¿P2P por PCIe en vez de NVLink? ¿NIC por TCP en vez de RDMA? Mira el log
  con `NCCL_DEBUG=INFO` (y `NCCL_DEBUG_SUBSYS`) (#link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[NCCL env]).
- *Bien en 1 nodo, mal en N* → red: GPUDirect RDMA desactivado, NICs mal mapeadas, anillos que cruzan _rails_, congestión.
- *Un nodo arrastra a todos* → straggler: bisección (repetir con subconjuntos de nodos) y health checks
  (#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03]; ejercicio *p32* del #web-link("docs/campus/bootcamp/gym.md")[Coding Gym]).

Tiempo de servilleta para un AllReduce de gradientes (_ilustrativo_): 8B en BF16 = 16 GB, 8 GPUs, busbw 360 GB/s →
$t = 1","75 times 16 \/ 360 approx 78$ ms. Entre 64 nodos con 1 GPU por nodo y busbw 45 GB/s (≈90 % de 400 Gb/s) →
$1","97 times 16 \/ 45 approx 0","7$ s. Por eso se solapa con el backward y se jerarquiza (intra-nodo primero).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4 · Interconexiones y `nccl-tests`] (Curso 1) · straggler detector *p32* en el #web-link("docs/campus/bootcamp/gym.md")[Coding Gym]\.

=== Autoevaluación

#pregunta([¿Qué diferencia hay entre `algbw` y `busbw` y cuál comparas con el hardware?])[
  algbw = S/t: útil para estimar la duración de tu operación, pero cae con más ranks. busbw = algbw × factor de la
  colectiva ($2 ( n - 1 ) \/ n$ en AllReduce): refleja el uso del enlace más lento y es comparable con el pico de NVLink, PCIe o red
  independientemente de $n$.
]
#pregunta([nccl-tests da algbw 200 GB/s en un AllReduce de 8 GPUs. ¿Cuál es el busbw?])[
  $200 times 2 times 7 \/ 8 = 350$ GB/s.
]
#pregunta([¿Por qué la curva de busbw sube con el tamaño del mensaje?])[
  Con mensajes pequeños domina la latencia fija (lanzamiento, sincronización, pasos del algoritmo); con mensajes grandes el
  tiempo es proporcional a tamaño/ancho de banda y busbw se acerca a la meseta del hardware.
]
#pregunta([busbw es bueno con 1 nodo y se hunde a 50 % con 2 nodos. ¿Qué compruebas?])[
  `NCCL_DEBUG=INFO`: que use IB/RoCE con GPUDirect RDMA (no sockets), qué NICs (`NCCL_IB_HCA`) y si los anillos cruzan
  rails (`NCCL_CROSS_NIC`). Después `ibstat`/contadores de puerto, errores de enlace, PFC/ECN en RoCE, y un test por pares
  para aislar un nodo o un cable malo.
]

== Micro-lectura 5 · NVLink/NVSwitch, PCIe, InfiniBand y RoCEv2: la topología manda (≈15 min)

=== Scale-up dentro del nodo

#styled-table(
  columns: (0.6fr, 0.7fr, 1.7fr),
  headers: ([Enlace], [Ancho de banda por GPU], [Fuente]),
  rows: (
    ([NVLink 4 (Hopper)], [900 GB/s, 18 enlaces], [#link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink]]),
    ([NVLink 5 (Blackwell)], [1.800 GB/s, 18 enlaces], [#link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink]]),
    ([NVLink 6 (Vera Rubin)], [3.000 GB/s (prelim.)], [#link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink]]),
    ([PCIe Gen5 x16], [128 GB/s], [#link("https://www.nvidia.com/en-us/data-center/h100/")[H100]]),
  ),
)

(Para Rubin, la página de #link("https://www.nvidia.com/en-us/data-center/hgx/")[HGX] da 3,6 TB/s por GPU: ambas cifras son
preliminares.) Las cifras de NVLink son *totales bidireccionales*: en Hopper, 25 GB/s por enlace *y sentido* × 18 = 450 GB/s por sentido
(#link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth]). PCIe 6.0 dobla Gen5: 64 GT/s y hasta
256 GB/s en x16 (#link("https://pcisig.com/pci-express-6.0-specification")[PCI-SIG]). Un *DGX H100* une sus 8 GPUs con *4 NVSwitch*
(900 GB/s GPU-a-GPU) y tiene *8 ConnectX-7* de hasta 400 Gb/s para la red de cómputo
(#link("https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html")[DGX H100 User Guide]). Con NVLink Switch, Blackwell
y Vera Rubin extienden el dominio NVLink a *72 GPUs* (NVL72) (#link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink]).

=== Scale-out entre nodos

- *InfiniBand NDR = 400 Gb/s* por puerto (#link("https://www.infinibandta.org/about-infiniband/")[IBTA];
  #link("https://www.nvidia.com/en-us/networking/quantum2/")[Quantum-2]: switch de 64 puertos de 400 Gb/s).
- *800 Gb/s* con Quantum-X800 (144 puertos de 800 Gb/s) (#link("https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/")[Quantum-X800]).
  Esta generación se denomina *XDR* (la doc de ConnectX-8 la lista como velocidad soportada).
- *RoCEv2*: RDMA encapsulado en *UDP* sobre Ethernet. Meta lo usa en su _backend_ de entrenamiento con topología Clos de dos
  niveles (RTSW como _leaf_, CTSW como _spine_), E-ECMP con hash del QP para dar entropía y, en 400G, solo *PFC* sin DCQCN
  (#link("https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/")[Meta, SIGCOMM 2024]).
  Llama 3 405B se entrenó en RoCE y los modelos pequeños en InfiniBand Quantum-2, ambos a 400 Gbps entre GPUs
  (#link("https://arxiv.org/abs/2407.21783")[Llama 3]).

Cuenta clave: 400 Gb/s = *50 GB/s* por GPU frente a 450 GB/s por sentido de NVLink 4: *≈9×* menos ancho de banda fuera del
nodo. Toda la estrategia de paralelismo sale de esta asimetría.

=== RDMA y GPUDirect

- *RDMA*: la NIC escribe/lee memoria remota sin pasar por la CPU ni copias del kernel (_kernel bypass_).
- *GPUDirect RDMA*: camino directo entre la GPU y un dispositivo PCIe de terceros (p. ej. la NIC) usando PCIe estándar
  (#link("https://docs.nvidia.com/cuda/gpudirect-rdma/")[CUDA GPUDirect RDMA]). Evita el rebote por memoria del host. En NCCL lo gobierna
  `NCCL_NET_GDR_LEVEL` según la distancia PCIe GPU–NIC (#link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[NCCL env]).

=== Rail-optimized y PXN

En una topología *rail-optimized*, la NIC-0 de cada servidor va al mismo switch _leaf_ (L0), la NIC-1 a L1, etc. Maximiza el
AllReduce y minimiza interferencia; *PXN* (NCCL 2.12) usa NVSwitch para mover primero el dato a la GPU del mismo rail que el
destino y así no cruzar rails (#link("https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/")[blog PXN]).
`NCCL_CROSS_NIC=0` fuerza a usar la misma NIC (mismo rail) en anillos y árboles
(#link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[NCCL env]).

```text
   L0      L1  ...  L7     <- un leaf por rail
   | \     | \      | \
 nodoA     nodoA    nodoA  (NIC0..NIC7 = GPU0..7)
   | /     | /      | /
 nodoB     nodoB    nodoB
 GPU i de cada nodo -> NIC i -> leaf Li
 1 salto entre GPUs del mismo índice
```

A escala de edificio, Llama 3 usó pods de 3.072 GPUs con bisección completa y sobre-suscripción *1:7* entre pods; el
scheduler y el paralelismo son _topology-aware_ para no cruzar pods (#link("https://arxiv.org/abs/2407.21783")[Llama 3]). Lo veremos
desde el lado del scheduler en la #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04]\.

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4 · NVLink / InfiniBand / RoCEv2] · #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.3 · cuellos de red RoCEv2 vs IB]\.

=== Autoevaluación

#pregunta([¿Cuánto ancho de banda tiene una H100 hacia otra GPU del nodo y hacia otro nodo?])[
  NVLink 4: 900 GB/s totales (450 GB/s por sentido). Fuera del nodo, con una ConnectX-7 NDR por GPU: 400 Gb/s = 50 GB/s.
  Unas 9× menos, por eso TP y EP se quedan dentro del dominio NVLink.
]
#pregunta([¿Qué es GPUDirect RDMA y qué pasa si no está activo?])[
  Camino directo GPU ↔ NIC por PCIe sin copiar a memoria del host. Sin él, los datos rebotan por la RAM de la CPU: más
  latencia, menos ancho de banda y CPU ocupada. Se ve en el log de `NCCL_DEBUG=INFO` y en un busbw entre nodos muy bajo.
]
#pregunta([Explica rail-optimized y por qué PXN ayuda.])[
  Cada NIC $i$ de todos los servidores cuelga del mismo leaf $i$: el tráfico entre GPUs del mismo índice está a un salto y no
  interfiere con otros rails. Si una GPU tiene que hablar con otra de distinto índice, PXN la reenvía primero por NVSwitch a
  la GPU local del rail correcto y evita cruzar rails en la red.
]
#pregunta([InfiniBand vs RoCEv2 para un cluster de entrenamiento: ¿qué dirías?])[
  Ambos dan RDMA a 400 Gb/s y Meta afinó los dos para rendimiento equivalente en Llama 3. RoCEv2 va sobre Ethernet/UDP
  (switches y operación Ethernet), pero su control de flujo es más grueso que el de IB (Meta) y exige afinar PFC/ECN, ECMP
  con entropía (E-ECMP) y la admisión de tráfico en la librería de colectivas. IB aporta reducción en switch (SHARP, vía CollNet). La
  elección suele ser operativa y de coste, no de pico teórico.
]
#pregunta([¿Por qué 'NVLink 900 GB/s' puede inducir a error en una cuenta?])[
  Es la suma de ambos sentidos de 18 enlaces. Para una transferencia en un sentido el techo es 450 GB/s, y lo que compara
  `busbw` es el cuello de botella unidireccional. Lo mismo con PCIe Gen5 x16: 128 GB/s es bidireccional.
]

== Fuentes

- Hugging Face, _The Ultra-Scale Playbook_: #link("https://huggingface.co/spaces/nanotron/ultrascale-playbook")
- Rajbhandari et al., _ZeRO_: #link("https://arxiv.org/abs/1910.02054")
- PyTorch, `fully_shard` (FSDP2): #link("https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html") · Zhao et al., _PyTorch FSDP_: #link("https://arxiv.org/abs/2304.11277")
- Shoeybi et al., _Megatron-LM_: #link("https://arxiv.org/abs/1909.08053") · Narayanan et al., _Efficient Large-Scale LM Training (PTD-P)_: #link("https://arxiv.org/abs/2104.04473")
- Huang et al., _GPipe_: #link("https://arxiv.org/abs/1811.06965") · Narayanan et al., _Memory-Efficient Pipeline-Parallel DNN Training_: #link("https://arxiv.org/abs/2006.09503")
- Lepikhin et al., _GShard_: #link("https://arxiv.org/abs/2006.16668") · Fedus et al., _Switch Transformers_: #link("https://arxiv.org/abs/2101.03961")
- Jiang et al., _Mixtral of Experts_: #link("https://arxiv.org/abs/2401.04088") · DeepSeek-AI, _DeepSeek-V3_: #link("https://arxiv.org/abs/2412.19437")
- Llama Team, _The Llama 3 Herd of Models_: #link("https://arxiv.org/abs/2407.21783")
- NCCL User Guide (2.32): #link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html")[collectives], #link("https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html")[env]
- NVIDIA blogs: #link("https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/")[NCCL 2.4 double binary trees], #link("https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/")[NCCL 2.12 PXN], #link("https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/")[NCCL 2.23 PAT]
- nccl-tests: #link("https://github.com/NVIDIA/nccl-tests")[README], #link("https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md")[PERFORMANCE.md]
- NVIDIA: #link("https://www.nvidia.com/en-us/data-center/nvlink/")[NVLink], #link("https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/")[Hopper in depth], #link("https://www.nvidia.com/en-us/data-center/h100/")[H100], #link("https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html")[DGX H100 User Guide], #link("https://docs.nvidia.com/cuda/gpudirect-rdma/")[GPUDirect RDMA], #link("https://www.nvidia.com/en-us/networking/quantum2/")[Quantum-2], #link("https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/")[Quantum-X800], #link("https://networking-docs.nvidia.com/connectx8hw/introduction")[ConnectX-8 (velocidades XDR/NDR)]
- PCI-SIG, PCIe 6.0: #link("https://pcisig.com/pci-express-6.0-specification") · IBTA, _About InfiniBand_: #link("https://www.infinibandta.org/about-infiniband/")
- Meta Engineering, _RoCE networks for distributed AI training at scale_: #link("https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/") (paper: #link("https://dl.acm.org/doi/10.1145/3651890.3672233"))
