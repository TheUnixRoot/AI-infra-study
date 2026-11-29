# Post-mortem · <título corto del incidente>

> Plantilla del ejercicio 6 de B5.4. Formato *blameless* inspirado en el capítulo
> [Postmortem Culture](https://sre.google/sre-book/postmortem-culture/) del libro de SRE de Google: se analizan
> sistemas y decisiones, no culpables. Rellena **todas** las secciones con datos del laboratorio (timestamps de
> `/api/state`, de la API de alertas de Prometheus, de los Events y de los pods). Lo que sea estimación, márcalo
> como *ilustrativo*.

| Campo | Valor |
| :--- | :--- |
| Fecha (UTC) | AAAA-MM-DD |
| Autor(es) | |
| Estado | borrador / revisado / cerrado |
| Severidad | SEV-1 / SEV-2 / SEV-3 (define tu escala) |
| Nodo(s) / GPU(s) | p. ej. `kwok-h100-02`, gpu 0 (`UUID` de la etiqueta del exporter) |
| Cargas afectadas | p. ej. `training/train-long-2x8` |

## 1. Resumen (3–5 líneas)

Qué pasó, a quién afectó, cuánto duró y cómo se resolvió.

## 2. Impacto

- Duración total (inyección del fallo → carga de nuevo `Running` en otro nodo): `__ min`.
- GPUs retiradas del pool: `__` (× horas = `__` GPU·h; si das un coste en euros, márcalo como *ilustrativo*).
- Trabajo perdido: pasos de entrenamiento desde el último checkpoint (en el lab no hay checkpoints: razónalo).
- ¿Se incumplió algún SLO? ¿Cuál?

## 3. Línea temporal (UTC)

| Hora | Evento | Fuente del dato |
| :--- | :--- | :--- |
| hh:mm:ss | Se inyecta XID 79 en `<nodo>` gpu `<n>` | `GET /api/state` → `updated_at` |
| hh:mm:ss | Prometheus ve `DCGM_FI_DEV_XID_ERRORS == 79` | consulta en Prometheus / Grafana |
| hh:mm:ss | Alerta `GpuCriticalXid` en *firing* | `GET /api/v1/alerts` → `activeAt` |
| hh:mm:ss | El controlador hace cordon + taint + Event | `kubectl get events --field-selector reason=GpuHardwareFault` |
| hh:mm:ss | `kubectl drain` desaloja los pods | salida de `kubectl drain` / Events del pod |
| hh:mm:ss | El pod de reemplazo está `Running` en otro nodo | `kubectl get pods -o wide` |
| hh:mm:ss | Nodo validado y devuelto al pool (`uncordon`) | en producción, tras `dcgmi diag -r 3` |

## 4. Detección

- **MTTD** = primera alerta en *firing* − inyección = `__ s`. ¿Qué lo limita? (`scrape_interval`, `evaluation_interval`, `for:` de la regla).
- ¿Qué señal llegó primero: el XID, la desaparición de lecturas (`GpuTelemetryMissing`) o una queja de usuario?

## 5. Respuesta y mitigación

- Pasos ejecutados (manuales y automáticos), con comandos.
- **MTTR** = carga recuperada − inyección = `__ min`.
- ¿Funcionaron las salvaguardas (idempotencia, límite de N nodos, `page_human`)? Evidencia.

## 6. Causa raíz y factores contribuyentes

- Causa inmediata (según el catálogo de XID de NVIDIA: XID 79 → `CONTACT_SUPPORT`).
- "5 porqués" hasta llegar a algo accionable por el equipo de plataforma.
- Factores que alargaron el incidente (p. ej. drain manual, sin nodo de repuesto, PDB bloqueando).

## 7. Qué fue bien / qué fue mal / dónde tuvimos suerte

- Bien:
- Mal:
- Suerte:

## 8. Acciones correctivas

| # | Acción | Tipo (prevenir / detectar / mitigar) | Responsable | Fecha objetivo | Ticket |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

## 9. Lecciones aprendidas

Dos o tres frases que le contarías a otro equipo de GPU SRE.
