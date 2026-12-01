#import "../theme.typ": *

= SD-04 · Pipeline de almacenamiento para checkpoints de entrenamiento

*60 min* · asignatura P3 (repasa A4; hueco "almacenamiento para entrenamiento" del plan de estudios) · método y rúbrica en
el #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[README] · referencia en `99_solutions_locked/system_design/sd_04_distributed_checkpoint_storage.md`
(*no la abras antes de intentarlo*).

Repaso previo: #web-link("ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai.md")[guía 04, micro-lectura 5 · checkpoints] (16 B/parámetro,
Lustre frente a S3, PyTorch DCP `async_save`, Young), #web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[guía 02]
(ZeRO/FSDP: quién guarda qué), #web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06 · números] (PCIe, NDR,
límites de S3, Tectonic de Llama 3). Lab: #web-link("b5_5_slurm_lab/LAB_SLURM.md")[Slurm, ejercicio 5] (fallo de nodo y
reanudación desde checkpoint atómico). Gym: p26 (token bucket), p31 (worker pool con backpressure), p34 (DAG), p35 (retry).

== Enunciado

#quote(block: true)[
  Un cliente entrena un LLM grande en miles de GPUs de tu AI Cloud y necesita *checkpoints de varios TB cada 30 minutos*.
  Hoy escribe síncronamente al sistema de ficheros compartido: las GPUs se paran minutos en cada guardado y, cuando varios
  jobs coinciden, el almacenamiento se satura y todos van lentos. Diseña el *pipeline de checkpoints*: desde la memoria de
  la GPU hasta el NVMe local, el almacenamiento distribuido y el object storage, *sin frenar las GPUs*, con garantías de
  consistencia y durabilidad, y con una *restauración rápida* tras un fallo.
]

== Preguntas de aclaración sugeridas

1. ¿Tamaño del modelo y del estado completo? ¿Cuántas GPUs y qué paralelismo?
2. ¿Cada cuánto checkpoint y cuánta parada de GPU es aceptable?
3. ¿Qué hay en cada nodo (RAM, NVMe, red de almacenamiento)?
4. ¿Qué almacenamiento compartido existe y con qué ancho de banda?
5. ¿Cuánto trabajo se puede perder? ¿Qué debe sobrevivir a qué fallo?
6. ¿Objetivo de tiempo de reanudación? ¿Con la misma topología?
7. ¿Cuántos jobs comparten el almacenamiento? ¿Retención?
8. ¿Qué queda fuera de alcance?

#plegable("info", [Respuestas del entrevistador (despliega solo después de preguntar; datos _ilustrativos_)])[
  - *Modelo*: denso de *70B* parámetros, Adam en precisión mixta, FSDP (ZeRO-3) dentro de grupos + DP; *2.048 H100*
    (256 nodos). El año que viene, uno de *405B* con el mismo clúster.
  - *Frecuencia*: cada *30 min*; la parada de GPU por checkpoint debe ser \< *1 %* del tiempo.
  - *Nodo*: \~2 TB de RAM de host, NVMe local con \~*10 GB/s* de escritura agregada, red de almacenamiento propia de
    *2×200 Gb/s* por nodo (separada de la red InfiniBand de cómputo).
  - *Compartido*: un FS paralelo POSIX (tipo Lustre) de 2 PB con \~*200 GB/s* agregados y un object storage compatible
    con S3 en la región.
  - *Pérdida aceptable*: como mucho 1 h de trabajo ante la caída de nodos; los checkpoints "hito" (cada 6 h) deben
    sobrevivir a la pérdida del FS y conservarse *90 días*.
  - *Reanudación*: \< *10 min* desde que hay nodos sanos; a veces con menos nodos (p. ej. 1.536 GPUs).
  - *Concurrencia*: hasta *5 jobs grandes* comparten el FS.
  - *Fuera de alcance*: la carga de datasets y el planificador (SD-02).
]
#plegable("warning", [Giros que puede introducir el entrevistador a mitad (para mocks en pareja)])[
  - El FS paralelo cae al 30 % de su ancho de banda en mitad de un checkpoint.
  - Hay que reanudar en 1.536 GPUs en lugar de 2.048.
  - Se descubre un checkpoint corrupto dos días después de escribirlo.
  - El cliente pasa al modelo de 405B sin cambiar el intervalo.
  - Los 5 jobs grandes hacen checkpoint a la vez en los minutos :00 y :30.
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
 tamaño del checkpoint (16 B/param)   = …
 bytes por GPU y por nodo             = …
 tiempo GPU -> RAM de host            = …
 tiempo RAM -> NVMe local             = …
 subida al FS / object (agregado)     = …
 peticiones PUT por checkpoint        = …
 MTBF del job e intervalo de Young    = …
 GPU-h perdidas por fallo             = …
 capacidad con la retención pedida    = …
```

=== 4. API

```text
 save(step, ...)  -> …
 commit / manifest (campos): …
 restore(run, step, nueva topología) -> …
 política de retención (campos): …
```

=== 5. Diagrama de alto nivel

```text
 GPU --> [ … ] --> [ … ] --> [ … ] --> [ … ]
                                 \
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

- Layout de claves / rutas: …
- Manifest y protocolo de commit: …
- Catálogo de checkpoints y retención: …

=== 8. Deep dive (elige 1–2)

- Escritura en niveles sin parar la GPU: …
- Consistencia (¿cuándo un checkpoint es válido?): …
- Restauración rápida y re-sharding: …
- Control de ráfagas entre jobs: …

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
- Alertas: …

=== 12. Coste

- …

=== 13. Evolución (405B, ×10 jobs, multi-región)

- …

*Autoevaluación:* puntúa con la #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[rúbrica] y, solo después, abre la referencia.
