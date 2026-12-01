#import "../theme.typ": *

= SD-03 · Monitorización predictiva y auto-remediación de una flota GPU

*60 min* · asignatura P3 (repasa A5) · método y rúbrica en el #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[README] · referencia en
`99_solutions_locked/system_design/sd_03_gpu_health_remediation.md` (*no la abras antes de intentarlo*).

Repaso previo: #web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03 · XID, DCGM y stragglers] (ciclo de vida
del fallo, catálogo XID, XID 154, `dcgmi health`/`diag`, cordon/drain), #web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06 · números]
(tasas de fallo de Llama 3, duraciones de `dcgmi diag`). Lab: #web-link("b5_4_k8s_gpu_lab/LAB_EXERCISES.md")[Kubernetes GPU, ejercicios 4–6]
(XID 79, PromQL, post-mortem y tu controlador de remediación). Gym: p30 (percentiles en streaming), p32 (stragglers),
p35 (retry y circuit breaker). Drills: #web-link("ai_infra_bootcamp/02_linux_fire_drills/README.md")[fire drills Linux]\.

== Enunciado

#quote(block: true)[
  Operas una flota de *miles de nodos GPU* que se alquilan a clientes (bare metal, Kubernetes o Slurm gestionados). Hoy
  muchos fallos los descubre el cliente antes que tú, un nodo averiado tarda días en volver y a veces se entrega a un cliente
  un nodo que falla en la primera hora. Diseña el sistema de *salud de la flota*: qué señales recoges (DCGM, XID, contadores
  de InfiniBand…), cómo *predices* fallos, cómo *validas* un nodo antes de asignarlo, cómo lo pones en *cuarentena* y
  cómo *reduces el MTTR* con auto-remediación, sin que la automatización se convierta en el mayor riesgo de la flota.
]

== Preguntas de aclaración sugeridas

1. ¿Tamaño y composición de la flota? ¿Qué orquestadores conviven?
2. ¿Qué telemetría existe hoy y con qué frecuencia?
3. ¿Qué pasa hoy cuando falla una GPU (proceso, tiempos)?
4. ¿Qué promete el contrato al cliente (aviso antes de drenar, créditos)?
5. ¿Objetivos: detección, MTTR, falsos positivos?
6. ¿Cuánto tiempo puede tardar la validación antes de entregar un nodo?
7. ¿Quién repara el hardware y cuánto tarda un RMA?
8. ¿Qué queda fuera de alcance?

#plegable("info", [Respuestas del entrevistador (despliega solo después de preguntar; datos _ilustrativos_)])[
  - *Flota*: *2.000 nodos* de 8 GPUs (*16.000 GPUs*, H100 y B200), en clústeres Kubernetes y Slurm gestionados y
    en bare metal.
  - *Telemetría*: dcgm-exporter en todos los nodos (cada 10–30 s), log del kernel centralizado, contadores de puerto
    InfiniBand disponibles en el sistema operativo; tickets de clientes en el sistema de soporte.
  - *Hoy*: un *40 %* de los fallos de hardware los reporta primero el cliente; MTTR medio de *3 días*; un 5 % de los
    nodos devueltos al pool vuelve a fallar en 24 h.
  - *Contrato*: avisar al cliente antes de drenar un nodo salvo fallo crítico; créditos si se incumple la disponibilidad.
  - *Objetivos*: detectar antes que el cliente ≥ *90 %* de los fallos de hardware; MTTR mediano \< *4 h* para lo que
    se resuelve con reset o reboot; *ningún* nodo entregado sin validación; la automatización nunca deja fuera más del
    *2 %* de la flota sin intervención humana.
  - *Validación*: la entrega de un nodo a un cliente puede esperar unos minutos, no una hora.
  - *Reparación*: un técnico in situ en horario laboral; un RMA tarda días.
  - *Tasas de fallo*: asume las publicadas por Meta para Llama 3 (guía 06).
  - *Fuera de alcance*: el planificador (SD-02) y la facturación de créditos.
]
#plegable("warning", [Giros que puede introducir el entrevistador a mitad (para mocks en pareja)])[
  - Tras actualizar dcgm-exporter, la mitad de las alertas deja de disparar.
  - Un corte de la red de gestión hace que 300 nodos dejen de reportar a la vez.
  - El mismo nodo vuelve tres veces en una semana con XID 79.
  - Un job de 512 GPUs va un 40 % más lento y no hay ningún XID.
  - Aparece XID 74 en las 8 GPUs de un nodo.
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
 fallos inesperados / día en la flota  = …
 muestras de telemetría / s            = …
 nodos fuera de servicio (L = λW)      = …
 coste de un nodo fuera 1 día          = …
 presupuesto de pre-flight por nodo    = …
 tiempo de dcgmi diag -r 1 / -r 2 / -r 3 = …
```

=== 4. API

```text
 estado de salud de un nodo (campos):  …
 evento de fallo (campos):             …
 acción de remediación (campos):       …
```

=== 5. Diagrama de alto nivel

```text
 nodo GPU: [ … ]  [ … ]  [ … ]
              \     |     /
               v    v    v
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

- Máquina de estados del nodo: …
- Historial por GPU (GUID): …
- Dónde vive el estado del controlador: …

=== 8. Deep dive (elige 1–2)

- Clasificación y política de acción: …
- Pre-flight antes de asignar: …
- Señales predictivas: …
- Salvaguardas de la automatización: …

=== 9. Fallos (del hardware y del propio sistema)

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

- SLIs del sistema de salud (MTTD, MTTR…): …
- Alertas: …

=== 12. Coste

- …

=== 13. Evolución (×10 nodos, nuevas generaciones, ML predictivo)

- …

*Autoevaluación:* puntúa con la #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[rúbrica] y, solo después, abre la referencia.
