#import "../theme.typ": *

= SD-05 · Plataforma _self-service_ de entrenamiento e inferencia batch sobre GPU compartida

*60 min* · asignatura P3 (repasa A5 y TC4) · método y rúbrica en el #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[README] · referencia en
`99_solutions_locked/system_design/sd_05_self_service_training_platform.md` (*no la abras antes de intentarlo*).

Repaso previo: #web-link("ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform.md")[guía 07 · Ray, Flyte y plataformas ML] (API, SDK,
máquina de estados, KubeRay, torchrun elástico), #web-link("ai_infra_bootcamp/00_study_guides_mobile/08_multitenancy_isolation_cost.md")[guía 08 · multi-tenancy y coste],
#web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04 · K8s y Slurm] (Kueue, checkpoints). Labs:
#web-link("b5_6_ml_platform_lab/README.md")[B5.6 plataforma ML] (API + SDK + torchrun + RayJob) y
#web-link("b5_4_k8s_gpu_lab/LAB_EXERCISES.md")[B5.4 Kubernetes GPU] (colas y preemption). Gym: p36 (ciclo de vida), p37 (DRF),
p38 (cuotas con préstamo), p35 (retry).

A diferencia de SD-02 (el planificador de un proveedor de AI Cloud), aquí *eres el equipo de plataforma de una empresa
usuaria*: tus clientes son los data scientists de la casa y el producto es que entrenen sin pensar en Kubernetes.

== Enunciado

#quote(block: true)[
  Una empresa de servicios financieros tiene *cientos de data scientists* repartidos en decenas de equipos. Hoy cada equipo
  pide GPUs por ticket, recibe acceso a un namespace y lanza a mano manifiestos copiados de otro equipo: hay GPUs reservadas
  ociosas, jobs que mueren a las 20 horas sin checkpoint y nadie sabe qué modelo se entrenó con qué datos. Diseña una
  *plataforma _self-service_* donde un data scientist envíe con un *SDK de Python* un entrenamiento (de 1 a 64 GPUs, con
  Ray o PyTorch distribuido), un barrido de hiperparámetros o una *inferencia batch*, y la plataforma se encargue de
  *colas y cuotas por equipo, ejecución distribuida, reintentos, checkpoints, cancelación, aislamiento, monitorización y
  visibilidad de coste*. El servicio online de modelos ya existe (lo hace otro equipo) y queda fuera.
]

== Preguntas de aclaración sugeridas

1. ¿Cuántos usuarios y equipos? ¿Cuántos jobs al día y de qué tamaños y duraciones?
2. ¿Qué flota hay (GPUs, nodos, red) y dónde vive (cloud gestionado, on-prem)? ¿Puede crecer bajo demanda?
3. ¿Qué frameworks usan hoy (PyTorch, Ray, notebooks)? ¿Hay ya un orquestador de pipelines?
4. ¿Qué garantías quiere cada equipo (cuota fija, _best effort_, plazos)?
5. ¿Qué datos se usan y qué restricciones regulatorias tienen (PII, residencia, auditoría)?
6. ¿Qué pasa hoy cuando un job falla? ¿Saben hacer checkpoint?
7. ¿Cómo se paga la capacidad (presupuesto central, por equipo)?
8. ¿Qué queda fuera de alcance?

#plegable("info", [Respuestas del entrevistador (despliega solo después de preguntar; datos _ilustrativos_)])[
  - *Usuarios*: \~*300* data scientists en *25* equipos; \~*2.000 jobs al día*, de los que el 80 % son de 1 GPU
    (barridos, experimentos) y unos pocos de 32–64 GPUs (fine-tuning de modelos de lenguaje propios) que duran 6–48 h.
    Inferencia batch nocturna: \~*40* jobs de 4–16 GPUs con plazo (_deadline_) a las 07:00.
  - *Flota*: clúster Kubernetes gestionado en un cloud con *64 nodos de 8× H100* (*512 GPUs*), NVLink dentro del nodo e
    InfiniBand entre nodos. Se pueden añadir hasta *128 GPUs* bajo demanda con 30–60 min de aprovisionamiento, y existe
    capacidad _spot/preemptible_ más barata.
  - *Frameworks*: PyTorch (DDP/FSDP) y algo de Ray; pipelines de datos en un orquestador existente que lanza contenedores.
  - *Garantías*: cada equipo tiene presupuesto anual en GPU-horas; 4 equipos de producto quieren *capacidad garantizada*.
  - *Datos*: hay _datasets_ con datos personales que solo pueden leer ciertos equipos y *no pueden salir de la región*.
    Auditoría exige saber quién lanzó qué, con qué imagen, código y datos, durante *años*.
  - *Fallos*: hoy un job grande que falla se relanza a mano desde cero; algunos equipos ya usan checkpoints de PyTorch.
  - *Coste*: capacidad central, pero dirección quiere _showback_ mensual por equipo y que la utilización real suba.
  - *Objetivos*: un data scientist nuevo lanza su primer job en *\< 1 día*; espera p95 de un job dentro de cuota
    *\< 10 min*; GPUs asignadas con utilización real media *> 70 %*; trabajo perdido por fallo de infraestructura
    *\< 30 min*; la inferencia batch cumple su plazo el *99 %* de las noches.
  - *Fuera de alcance*: el servicio online de modelos, el _feature store_ y el entrenamiento en otros clouds.
]
#plegable("warning", [Giros que puede introducir el entrevistador a mitad (para mocks en pareja)])[
  - El cliente del SDK hace `submit`, la red se corta y repite: ahora hay dos jobs de 64 GPUs.
  - Un equipo lanza 3.000 jobs de 1 GPU a las 18:00 y la inferencia batch nocturna no arranca.
  - Un nodo da XID 79 a mitad de un fine-tuning de 64 GPUs que lleva 30 horas.
  - Seguridad pide que los datos con PII no compartan nodo con jobs de otros equipos.
  - Dirección pregunta por qué la factura de GPU subió un 40 % si "nadie ha entrenado más".
  - Un equipo quiere usar su propio framework de orquestación en vez del SDK.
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
 jobs/día y pico de envíos por minuto   = …
 GPU-horas/día disponibles vs pedidas   = …
 MTBF de un job de 64 GPUs y 30 h       = …
 intervalo de checkpoint                = …
 coste de 1 % de GPUs ociosas al mes    = …
 tamaño del registro de auditoría/año   = …
```

=== 4. API y SDK

```text
 SDK:   client.submit(…) / wait / cancel / logs
 API:   POST /v1/jobs (campos: …) · cabecera Idempotency-Key
 estado del job: …
 errores que ve el usuario: …
```

=== 5. Diagrama de alto nivel

```text
 SDK / CLI / orquestador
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

- Estado de los jobs (fuente de verdad): …
- Cuotas, prioridades y presupuestos: …
- Auditoría y linaje (imagen, código, datos, modelo): …

=== 8. Deep dive (elige 1–2)

- Ciclo de vida: idempotencia, reintentos por clase de fallo, cancelación: …
- Colas, cuotas garantizadas y préstamo entre equipos: …
- Aislamiento de datos sensibles: …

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

=== 13. Evolución (×5 usuarios, multi-región, más tipos de carga)

- …

*Autoevaluación:* puntúa con la #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[rúbrica] y, solo después, abre la referencia.
