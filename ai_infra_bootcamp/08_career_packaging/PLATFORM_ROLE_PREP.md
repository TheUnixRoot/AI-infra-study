# Preparar un puesto de *AI Platform Engineer* (training + inference sobre GPU compartida)

Plantilla para ofertas del tipo "Senior AI Platform Engineer — self-service training and inference on shared GPU
infrastructure" (por ejemplo, la de una fintech que pide Flyte/Ray, Kubernetes, colas, autoscaling, ciclo de vida de jobs,
multi-tenancy y visibilidad de coste). Úsala con la oferta concreta delante: **las afirmaciones sobre la empresa salen solo de su
oferta o de sus páginas públicas**, nunca de memoria.

## 1. Mapa oferta → evidencia

Rellena la última columna con **tu** evidencia (trabajo o repo). Si una fila queda vacía, ese es el hueco que estudiar.

| La oferta pide | Dónde se estudia en el máster | Tu evidencia (proyecto, cifra, enlace) |
| :--- | :--- | :--- |
| Plataforma *self-service* de training, distributed training e inference | [Guía 07](../00_study_guides_mobile/07_ray_flyte_ml_platform.md), [lab B5.6](../../b5_6_ml_platform_lab/README.md), [SD-05](../07_system_design_nebius/sd_05_self_service_training_platform.md) | |
| APIs, SDKs y workflows que automatizan envío, aprovisionamiento y ejecución | Lab B5.6 (API + SDK), Gym p36 | |
| Orquestación con Flyte, Ray o equivalentes | Guía 07, lab B5.6 | |
| Colas, reparto de recursos y autoscaling en Kubernetes con GPU | [Guía 04](../00_study_guides_mobile/04_k8s_and_slurm_for_ai.md), [lab B5.4](../../b5_4_k8s_gpu_lab/README.md), Gym p37–p38 | |
| Ciclo de vida: checkpoints, reintentos, recuperación, cancelación | Gym p35–p36, [lab Slurm](../../b5_5_slurm_lab/README.md), SD-04 | |
| Monitorización, aislamiento multi-tenant, visibilidad de coste | [Guía 08](../00_study_guides_mobile/08_multitenancy_isolation_cost.md), [guía 03](../00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md) | |
| Python excelente y plataformas backend en producción | [Coding Gym](../01_coding_gym/README.md) (38 problemas) + tu trabajo actual | |
| Sistemas distribuidos fiables, observabilidad, *ownership* operativo | [Fire drills](../02_linux_fire_drills/README.md), Curso 2 B4 (SLOs) | |

## 2. Cinco historias que hay que llevar preparadas (en inglés, 60–90 s cada una)

Formato STAR (*Situation, Task, Action, Result*) + "what I'd do differently". Una cifra real por historia o ninguna.

1. **A platform I built that other engineers used** (self-service: quién lo usaba, qué automatizaba, adopción).
2. **An incident I owned end to end** (detección, mitigación, causa raíz, *post-mortem*, qué cambió en la plataforma).
3. **A trade-off between reliability and cost** (p. ej. reservar capacidad frente a usar spot/preemptible; cómo lo mediste).
4. **Making a multi-tenant system fair** (cuotas, prioridades, un "vecino ruidoso" y cómo lo resolviste).
5. **Disagreeing with a design and how it was resolved** (datos, prototipo, compromiso; sin culpar a nadie).

Esqueleto para escribirlas:

```text
Situation: <equipo, escala, restricción>          Task: <qué te tocaba a ti>
Action: <3 decisiones técnicas concretas>          Result: <métrica real o resultado verificable>
Learned: <qué harías distinto / qué convertiste en estándar>
```

## 3. Ángulo de un entorno regulado (fintech), en general

Sin suponer nada de una empresa concreta, en banca y pagos suelen pesar más que en otros sectores:

- **Trazabilidad**: quién lanzó qué job, con qué datos, qué imagen y qué versión de modelo (registro de auditoría inmutable).
- **Mínimo privilegio** y separación de entornos; secretos fuera del código; identidades de carga en vez de claves estáticas.
- **Residencia y clasificación de datos**: dónde pueden vivir los datos de entrenamiento y qué puede salir del perímetro.
- **Gestión del cambio**: despliegues progresivos, aprobaciones y *rollback* probado; IaC y GitOps como evidencia.
- **Coste visible por equipo**: *showback*/*chargeback* para que las GPU compartidas no sean "gratis" para nadie.

Prepara una frase de cómo **tu plataforma** cumpliría cada punto sin frenar a los data scientists (los guardarraíles van en la
plataforma, no en tickets).

## 4. Preguntas para hacer al final

- ¿Qué parte del ciclo de vida de un modelo es hoy más manual para los data scientists?
- ¿Cómo se reparte hoy la capacidad de GPU entre equipos y qué conflictos genera?
- ¿Training e inference comparten clúster? ¿Cómo se prioriza cuando hay presión?
- ¿Qué métricas usa el equipo para saber si la plataforma va bien (adopción, tiempo en cola, utilización, coste)?
- ¿Cómo es la guardia (*on-call*) y qué incidentes fueron los más instructivos el último año?

## 5. Comprobación antes de la entrevista

- [ ] Tabla de la sección 1 rellena; cada hueco tiene plan de estudio o se reconoce con honestidad en la entrevista.
- [ ] Las 5 historias escritas y contadas en voz alta (cronometradas).
- [ ] Un diseño de 45–60 min practicado en voz alta (SD-05 o SD-02) con la rúbrica del [método](../07_system_design_nebius/README.md).
- [ ] Gym p36–p38 resueltos sin ayuda y en < 45 min.
