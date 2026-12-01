#import "../theme.typ": *

= SD-02 · Planificador multi-tenant de 1.000+ GPUs

*60 min* · asignatura P3 (repasa A4 y A5) · método y rúbrica en el #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[README] · referencia en
`99_solutions_locked/system_design/sd_02_gpu_cluster_scheduler.md` (*no la abras antes de intentarlo*).

Repaso previo: #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04 · K8s y Slurm] (Kueue, gang, TAS, Slurm),
#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[guía 02 · distribuido y NCCL] (por qué manda la topología),
#web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06 · números]\. Labs: #web-link("b5_4_k8s_gpu_lab/LAB_EXERCISES.md")[Kubernetes GPU]
(ejercicios 1–3: gang, preemption, topología) y #web-link("b5_5_slurm_lab/LAB_SLURM.md")[Slurm] (particiones, preemption,
checkpoint/restart). Gym: p32 (stragglers), p34 (DAG), p35 (retry).

== Enunciado

#quote(block: true)[
  Un AI Cloud tiene un clúster de *más de 1.000 GPUs* (H100 y B200) compartido por decenas de equipos y clientes. Hoy cada
  equipo tiene nodos asignados a mano: unos están ociosos mientras otros esperan días. Diseña el *planificador*: colas y
  cuotas multi-tenant, *gang scheduling* de entrenamientos distribuidos, colocación consciente de la *topología
  NVLink/InfiniBand*, *prioridades* entre entrenamiento, fine-tuning e inferencia, y *preemption* sin perder el trabajo
  hecho (checkpointing). Los usuarios llegan tanto desde Kubernetes como desde Slurm.
]

== Preguntas de aclaración sugeridas

1. ¿Composición exacta de la flota y topología de red (dominio NVLink, bloques, sobre-suscripción)?
2. ¿Cuántos tenants y qué garantías tienen (cuota nominal, contrato)?
3. ¿Mezcla de cargas: tamaños, duraciones, prioridades?
4. ¿Qué interfaz usan hoy los usuarios (K8s, Slurm, ambos)?
5. ¿Objetivos: utilización, tiempo de espera, equidad?
6. ¿Los jobs saben hacer checkpoint? ¿Cuánto cuesta?
7. ¿Qué fallos de hardware esperamos y quién los gestiona?
8. ¿Qué queda fuera de alcance?

#plegable("info", [Respuestas del entrevistador (despliega solo después de preguntar; datos _ilustrativos_)])[
  - *Flota*: 128 nodos HGX H100 (1.024 GPUs) y 64 nodos HGX B200 (512 GPUs): *1.536 GPUs*. Cada nodo es un dominio
    NVLink de 8 GPUs; red de cómputo InfiniBand _rail-optimized_, una NIC por GPU.
  - *Topología*: bloques de *32 nodos (256 GPUs)* con bisección completa dentro del bloque; entre bloques, la red
    está sobre-suscrita *1:4*.
  - *Tenants*: \~30 entre equipos internos y clientes con contrato. Algunos contratos garantizan GPUs (p. ej. 512 H100);
    el resto compra "best effort".
  - *Cargas*: pre-entrenamiento de 256–1.024 GPUs durante días o semanas; fine-tuning de 8–64 GPUs durante horas;
    *inferencia* (la plataforma de SD-01) con la prioridad más alta y demanda elástica; notebooks de 1 GPU.
  - *Interfaces*: los equipos de investigación usan `sbatch`/`srun`; producto e inferencia, Kubernetes.
  - *Objetivos*: GPUs asignadas ≥ *90 %* del tiempo; espera p95 de jobs de alta prioridad \< *15 min*; ningún job
    grande en inanición más de 24 h.
  - *Checkpoint*: los jobs usan PyTorch DCP con guardado asíncrono (bloqueo \~*5 s*); el checkpoint completo de los
    jobs grandes ronda *1 TB*.
  - *Fallos*: asume tasas como las publicadas por Meta para Llama 3 (guía 06).
  - *Fuera de alcance*: el almacenamiento de checkpoints (SD-04), la remediación de hardware (SD-03) y la facturación.
]
#plegable("warning", [Giros que puede introducir el entrevistador a mitad (para mocks en pareja)])[
  - El cliente con 512 H100 garantizadas las reclama mientras otros equipos las tienen prestadas.
  - Un job de 1.024 GPUs lleva 6 h en cola mientras entran jobs pequeños sin parar.
  - Se cae un nodo dentro de un job de 512 GPUs.
  - Inferencia necesita 64 GPUs más en 5 minutos por un pico de tráfico.
  - Un cliente nuevo exige que sus nodos no se compartan con nadie, ni a nivel de red.
]

== Plantilla en blanco

=== 1. Requisitos funcionales

- …
- …
- Fuera de alcance: …

=== 2. Requisitos no funcionales y SLOs

#styled-table(
  columns: (0.6fr, 1.3fr, 1.2fr),
  headers: ([SLI], [Objetivo], [Ventana]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

El requisito que domina el diseño es: …

=== 3. Estimaciones (supuestos primero)

```text
 GPUs, nodos, bloques                  = …
 decisiones de scheduling por minuto   = …
 MTBF de un job de 1.024 GPUs          = …
 intervalo de checkpoint (Young)       = …
 coste de preemptar un job de 512 GPUs = … GPU-h = … USD
 coste de 1 % de GPUs ociosas al mes   = …
```

=== 4. API

```text
 envío de job (campos):      …
 cola / cuota (campos):      …
 topología (campos):         …
 estado del job:             …
```

=== 5. Diagrama de alto nivel

```text
 sbatch / kubectl
        |
        v
   [ … ] --> [ … ] --> [ … ]
                 |
                 v
              [ … ]
```

=== 6. Componentes

#styled-table(
  columns: (0.7fr, 1.0fr, 1.3fr),
  headers: ([Componente], [Responsabilidad], [Tecnología candidata]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 7. Datos y estado

- Inventario y topología: …
- Cuotas, préstamos y prioridades: …
- Estado de cada job (fase, último checkpoint): …

=== 8. Deep dive (elige 1–2)

- Admisión gang + colocación topológica: …
- Preemption con checkpoint (selección de víctimas, señales): …
- Fragmentación e inanición de jobs grandes: …

=== 9. Fallos

#styled-table(
  columns: (0.6fr, 1.1fr, 1.2fr),
  headers: ([Fallo], [Detección], [Mitigación]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 10. Trade-offs

#styled-table(
  columns: (0.6fr, 1.8fr, 0.6fr),
  headers: ([Decisión], [Alternativa descartada], [Por qué]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 11. Métricas y alertas

- SLIs: …
- Métricas que explican: …
- Alertas: …

=== 12. Coste

- …

=== 13. Evolución (×10 GPUs, NVL72, multi-clúster)

- …

*Autoevaluación:* puntúa con la #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[rúbrica] y, solo después, abre la referencia.
