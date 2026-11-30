# Progreso del Bootcamp

<div data-bootcamp-progress></div>

> En el **campus web** las casillas son interactivas y se guardan en tu navegador (`localStorage`); aquí arriba ves el resumen
> (checklist + Coding Gym + horas de foco). En el **repositorio**, edita este fichero a mano; la tabla del Coding Gym se regenera sola con
> `python3 run_gym.py --test/--timer` y puedes traer el progreso de la web con `python3 run_gym.py --import-progress gym_progress.json`.

**Última revisión:** 2026-11-29 · **Fecha límite:** 1 de marzo de 2027

## Fase 1 · Guías de estudio móvil

- [ ] 01 · LLM serving internals (prefill/decode, KV-cache, PagedAttention, SLA)
- [ ] 02 · Paralelismo distribuido y NCCL (DP/TP/PP/EP/ZeRO, `algbw`/`busbw`)
- [ ] 03 · Fiabilidad GPU: XID, DCGM, health checks, drain, stragglers
- [ ] 04 · K8s y Slurm para IA (GPU Operator, DRA, MIG/time-slicing, gang scheduling)
- [ ] 05 · Chuleta Linux/redes/SRE (síntoma → comando)
- [ ] 06 · Números que hay que saberse y cuentas de servilleta

## Fase 2 · Coding Gym (38 problemas)

<!-- GYM:START -->
**Coding Gym:** 0/38 resueltos (0 sin ayuda) · Bloque A 0/25 · Bloque B 0/13 · foco acumulado: 0 h 00 min en 0 sesiones

| ID | Problema | Nivel | Estado | Intentos |
| :-- | :-- | :-: | :-- | --: |
| p01 | Two Sum | 🟢 | ⬜ pendiente | 0 |
| p02 | Group Anagrams | 🟡 | ⬜ pendiente | 0 |
| p03 | Top K Frequent Elements | 🟡 | ⬜ pendiente | 0 |
| p04 | Product of Array Except Self | 🟡 | ⬜ pendiente | 0 |
| p05 | Longest Consecutive Sequence | 🟡 | ⬜ pendiente | 0 |
| p06 | 3Sum | 🟡 | ⬜ pendiente | 0 |
| p07 | Container With Most Water | 🟡 | ⬜ pendiente | 0 |
| p08 | Longest Substring Without Repeating Characters | 🟡 | ⬜ pendiente | 0 |
| p09 | Minimum Window Substring | 🔴 | ⬜ pendiente | 0 |
| p10 | Valid Parentheses | 🟢 | ⬜ pendiente | 0 |
| p11 | Daily Temperatures (monotonic stack) | 🟡 | ⬜ pendiente | 0 |
| p12 | Kth Largest Element in a Stream | 🟡 | ⬜ pendiente | 0 |
| p13 | Find Median from Data Stream | 🔴 | ⬜ pendiente | 0 |
| p14 | Search in Rotated Sorted Array | 🟡 | ⬜ pendiente | 0 |
| p15 | Koko Eating Bananas (búsqueda binaria sobre la respuesta) | 🟡 | ⬜ pendiente | 0 |
| p16 | Time Based Key-Value Store | 🟡 | ⬜ pendiente | 0 |
| p17 | Binary Tree Level Order Traversal | 🟡 | ⬜ pendiente | 0 |
| p18 | Validate Binary Search Tree | 🟡 | ⬜ pendiente | 0 |
| p19 | Number of Islands | 🟡 | ⬜ pendiente | 0 |
| p20 | Course Schedule II (Topological Sort) | 🟡 | ⬜ pendiente | 0 |
| p21 | Network Delay Time (Dijkstra) | 🟡 | ⬜ pendiente | 0 |
| p22 | Word Ladder (BFS) | 🔴 | ⬜ pendiente | 0 |
| p23 | Merge Intervals | 🟡 | ⬜ pendiente | 0 |
| p24 | Meeting Rooms II (mínimo de salas / GPUs) | 🟡 | ⬜ pendiente | 0 |
| p25 | Gas Station (greedy) | 🟡 | ⬜ pendiente | 0 |
| p26 | Token Bucket y Sliding Window Rate Limiter (thread-safe) | 🔴 | ⬜ pendiente | 0 |
| p27 | LRU Cache con TTL y métricas de hit-rate | 🟡 | ⬜ pendiente | 0 |
| p28 | Consistent Hashing Ring con nodos virtuales | 🟡 | ⬜ pendiente | 0 |
| p29 | Mini Continuous Batching Scheduler | 🔴 | ⬜ pendiente | 0 |
| p30 | Parser streaming de logs con p50/p95/p99 en memoria O(1) | 🔴 | ⬜ pendiente | 0 |
| p31 | Worker Pool asyncio con backpressure, timeouts y graceful shutdown | 🔴 | ⬜ pendiente | 0 |
| p32 | Detector de stragglers en telemetría de clúster GPU | 🟡 | ⬜ pendiente | 0 |
| p33 | Merge K streams de logs ordenados por timestamp | 🟡 | ⬜ pendiente | 0 |
| p34 | Jobs en DAG: ciclos, niveles y ejecución paralela | 🔴 | ⬜ pendiente | 0 |
| p35 | Retry con Exponential Backoff + Full Jitter + Circuit Breaker | 🔴 | ⬜ pendiente | 0 |
| p36 | Ciclo de vida de un job: submit idempotente, reintentos, preemption y cancelación | 🟡 | ⬜ pendiente | 0 |
| p37 | Reparto justo multi-recurso entre equipos: Dominant Resource Fairness (DRF) | 🟡 | ⬜ pendiente | 0 |
| p38 | Admisión con cuotas por equipo, préstamo y recuperación (estilo Kueue) | 🔴 | ⬜ pendiente | 0 |
<!-- GYM:END -->

- [ ] Bloque A completo (25 algoritmos) — todos resueltos al menos una vez
- [ ] Bloque B completo (13 problemas de sistemas/AI Infra)
- [ ] Repetición espaciada: todos los 🟠 repetidos sin ayuda (+2/+7/+21 días)
- [ ] 3 bloques de 25 min seguidos resolviendo 2 problemas medios sin pausa (simulacro)

## Fase 3 · Fire drills Linux/redes (8)

- [ ] drill 01 · OOM por cgroup (exit 137)
- [ ] drill 02 · Agotamiento de descriptores (`Too many open files`)
- [ ] drill 03 · DNS y enrutado
- [ ] drill 04 · CPU al 100 % / bloqueo con `strace`
- [ ] drill 05 · «No space left on device» con `df` libre (inodos / fichero borrado abierto)
- [ ] drill 06 · Zombis y señales (PID 1, SIGTERM)
- [ ] drill 07 · Nginx 502/504
- [ ] drill 08 · Deadlock / pool agotado en Python

## Fase 4 · Lab Kubernetes GPU local (kind + KWOK + Kueue)

- [ ] `setup_cluster.sh` funciona (8 nodos GPU simulados)
- [ ] Ej. 1 · Gang scheduling de un job multinodo
- [ ] Ej. 2 · Preemption de inferencia sobre entrenamiento
- [ ] Ej. 3 · Topology spread
- [ ] Ej. 4 · Inyección de XID 79 + drenado automático (controlador propio)
- [ ] Ej. 5 · Consulta PromQL en Grafana
- [ ] Ej. 6 · Post-mortem

## Fase 5 · Slurm local y kits cloud

- [ ] Lab Slurm: 5 ejercicios (incl. fallo de nodo en job multinodo y recuperación desde checkpoint)
- [ ] Kit vLLM: `[PREP]` local completado
- [ ] Kit vLLM: ráfaga cloud ejecutada y resultados descargados
- [ ] Kit NCCL: `[PREP]` local completado
- [ ] Kit NCCL: ráfaga cloud ejecutada y gráfica `algbw`/`busbw` generada
- [ ] Instancias cloud **destruidas** (`TEARDOWN_CHECKLIST.md`)

## Fase 6 · System design y packaging

- [ ] `sd_01` Plataforma de inferencia multi-tenant (diseño en blanco → comparar con la referencia)
- [ ] `sd_02` Planificador de clúster GPU 1 000+ GPUs
- [ ] `sd_03` Monitorización predictiva y auto-remediación de flota
- [ ] `sd_04` Almacenamiento distribuido de checkpoints
- [ ] Mock de system design cronometrado (60 min) con rúbrica
- [ ] README de `Logfit` publicado
- [ ] Bullets de CV con **mis** métricas reales

## Plan de Navidades (14 días)

- [ ] Día 1 · dom 20 dic
- [ ] Día 2 · lun 21 dic
- [ ] Día 3 · mar 22 dic
- [ ] Día 4 · mié 23 dic
- [ ] Día 5 · jue 24 dic
- [ ] Día 6 · vie 25 dic
- [ ] Día 7 · sáb 26 dic · Mock 1
- [ ] Día 8 · dom 27 dic
- [ ] Día 9 · lun 28 dic
- [ ] Día 10 · mar 29 dic
- [ ] Día 11 · mié 30 dic
- [ ] Día 12 · jue 31 dic
- [ ] Día 13 · vie 1 ene
- [ ] Día 14 · sáb 2 ene · Mock completo (3 h)
