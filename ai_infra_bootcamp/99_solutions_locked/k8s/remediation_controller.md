# B5.4 · Controlador de remediación de nodos GPU (mini Node Problem Detector)

Plantilla: `b5_4_k8s_gpu_lab/remediation_controller/controller.py` · tests: `b5_4_k8s_gpu_lab/remediation_controller/tests/`
· solución: [`remediation_controller.py`](remediation_controller.py).

## Hint 1

Separa tres preguntas y no las mezcles en una sola función: **¿qué está roto?** (solo mira las muestras), **¿qué
debería hacer?** (mira además el estado actual de los nodos) y **¿cómo lo hago?** (habla con la API). La segunda es la
difícil: piensa qué pasa si el controlador se ejecuta dos veces seguidas con el mismo XID todavía visible, y qué pasa si
un fallo de red hace que *todos* los nodos parezcan rotos a la vez.

## Hint 2

- `detect_faults`: recorre las muestras una vez; el nodo sale de `hostname` (o `Hostname`); clasifica por nombre de
  métrica (`XID_METRICS`, `ECC_DBE_METRICS`, `CLOCK_EVENT_METRICS`) y por valor. Usa un `set` por nodo para no duplicar
  hallazgos y ordena al final con la clave `(int(gpu), kind, code)`.
- `plan_remediation`: el **estado del clúster es la memoria** del controlador. "Ya remediado" = el nodo tiene un taint con
  `policy.taint_key`; eso da la idempotencia sin guardar nada en disco. El presupuesto es
  `max_remediated_nodes − (nodos ya en cuarentena en TODO el clúster)`, no solo los de esta pasada. Recorre los nodos en
  orden alfabético para que el plan sea determinista; cuando el presupuesto llega a 0, `rate-limited` + `page_human`.
- `merge_taints`: un taint se identifica por `(key, effect)`; filtra y añade al final, sin mutar la entrada.
- `execute_plan`: un `try/except` por acción y un conjunto de nodos fallidos para saltar el resto de acciones de ese nodo
  (no cordones a medias sin Event, ni taints sin cordon, sin parar al resto de la flota).

## Solución

Ver [`remediation_controller.py`](remediation_controller.py). Ideas clave:

1. **Funciones puras + interfaz estrecha** (`KubeAPI` con 4 métodos): toda la lógica se testea con un cliente falso en
   milisegundos; el adaptador real (`KubernetesAPI` en `remediation_common.py`) es trivial.
2. **Clasificación por catálogo**: crítico = XID cuya *Tenant In-Operation Action* del Xid Catalog de NVIDIA no se arregla
   reiniciando la aplicación (48, 64, 74, 79, 95, 119, 120) y cualquier ECC DBE; XID de aplicación (13, 31, 43...) y
   *thermal throttling* son `warning` (se observan, no se aíslan). En drivers recientes, el XID 154 (*GPU Recovery
   Action*) permitiría delegar esa tabla en el propio driver.
3. **Idempotencia sin estado propio**: el taint `gpu-health=<causa>:NoSchedule` es a la vez la acción, la documentación
   de la causa en el nodo y la marca de "ya hecho". La segunda pasada produce un plan vacío.
4. **Límite de radio de impacto**: nunca más de `N` nodos en cuarentena a la vez, contando los que ya lo están; por
   encima, se pagina a un humano. Protege contra bugs del detector, métricas corruptas o un fallo de red que haga
   desaparecer la telemetría de media flota.
5. **No drenar automáticamente**: el controlador hace `cordon` + taint + Event; el *drain* (que desaloja pods y respeta los
   PodDisruptionBudgets) queda como decisión explícita. Con RBAC de mínimo privilegio el controlador ni siquiera puede
   desalojar (`b5_4_k8s_gpu_lab/remediation_controller/k8s/rbac.yaml`).

Complejidad: `O(S + N log N)` por reconciliación (S muestras, N nodos con hallazgos).

Errores típicos: comparar `gpu` como string al ordenar (`"10" < "2"`); contar el presupuesto solo con los nodos de esta
pasada; duplicar el taint en cada reconciliación; mutar la lista de taints recibida; crear un Event nuevo en cada pasada
(spam de eventos); parar toda la ejecución porque falló un nodo.

Variantes de entrevista: ¿cómo lo harías *event-driven* (watch de Nodes + alertas de Alertmanager por webhook) en vez de
*polling*? ¿Cómo distingues "GPU rota" de "exporter caído" (ausencia de series de un nodo entero frente a una GPU)? ¿Qué
cambiarías para Slurm (`scontrol update NodeName=... State=drain Reason=...`)? ¿Cómo devolverías el nodo al pool tras
`dcgmi diag -r 3` sin carreras con el propio controlador?
