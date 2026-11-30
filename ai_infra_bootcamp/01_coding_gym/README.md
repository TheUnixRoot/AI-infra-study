# Coding Gym · 38 problemas para entrevistas Infra/SRE (sin IA)

Entrenamiento de programación en vivo para entrevistas **Senior AI Infrastructure / SRE**: 25 algoritmos troncales (estilo NeetCode esencial)
y 13 problemas aplicados a sistemas (rate limiter, LRU+TTL, consistent hashing, continuous batching, percentiles en streaming, worker pool,
stragglers GPU, merge de logs, DAG de jobs, retry + circuit breaker, ciclo de vida de jobs, reparto justo DRF y cuotas estilo Kueue).

> **Regla del gimnasio:** solo enunciado, SDK y documentación oficial. Cada problema enlaza la suya (`--show` en el CLI, panel «Documentación
> oficial» en la web). Las soluciones están en `../99_solutions_locked/` y no se abren antes de intentarlo.

## Dos formas de usarlo

### 🌐 En el campus web (PC o móvil)

Página **Coding Gym en vivo** del campus (`docs/campus/bootcamp/gym.md`): editor con resaltado y barra de símbolos para móvil, botón **Validar**
(ejecuta los mismos tests que el CLI dentro del navegador con Pyodide), **Ejecutar** (tu archivo con `print`), cronómetro de bloque y progreso
local. Tras **3** intentos fallidos se desbloquea la pista 1, tras **4** la pista 2 y tras **5** la solución.

- Primera carga: ~10 MB (Pyodide) desde jsDelivr; después queda en la caché del navegador. Requiere conexión la primera vez.
- Móvil: sirve para leer, pensar el algoritmo y escribir el esqueleto; para sesiones largas, teclado físico.
- Los tests que necesitan hilos reales (`threading`) se **omiten en el navegador** y solo corren en local.
- Exporta/importa el progreso (JSON) para pasarlo entre dispositivos y a `PROGRESS.md` (`--import-progress`).

### 💻 En local (CLI)

```bash
cd ai_infra_bootcamp/01_coding_gym
export TMP=/d/tmp/bootcamp TEMP=/d/tmp/bootcamp      # Windows: C: casi lleno; usa D:

python run_gym.py --list              # los 38 problemas con tu estado (⬜ 🔄 ✅ 🟠)
python run_gym.py --next              # siguiente pendiente: enunciado + documentación oficial
python run_gym.py --show p07          # enunciado y enlaces de un problema concreto
# … editas problems/p07_*.py …
python run_gym.py --test p07          # valida (tests de enunciado, bordes y rendimiento)
python run_gym.py --hint p07          # pista (se desbloquea tras 3 intentos fallidos; 4 para la 2ª)
python run_gym.py --solution p07      # solución (tras 2 pistas y 5 fallos); queda como «con ayuda»
python run_gym.py --timer 25          # bloque cronometrado (con --id p07 para fijar problema)
python run_gym.py --import-progress gym_progress.json   # trae el progreso exportado desde la web
```

En Windows usa `python` (en Linux/macOS, `python3`). `--test` ejecuta tus tests en un subproceso con límite de tiempo (60 s por defecto,
`--timeout`): un bucle infinito o una complejidad equivocada se corta con un mensaje claro. Cada `--test` y `--timer` actualiza el bloque
`<!-- GYM:START -->…<!-- GYM:END -->` de [`../PROGRESS.md`](../PROGRESS.md) y el estado en `../.gym_state.json`.

## Estructura

```text
01_coding_gym/
├── run_gym.py          CLI (--list/--next/--show/--test/--hint/--solution/--timer/--audit/--import-progress)
├── gym_runner.py       motor de validación (stdlib; el mismo fichero corre en el navegador con Pyodide)
├── catalog.json        los 38 problemas: bloque, tema, nivel, complejidad y enlaces a documentación oficial
├── problems/pXX_*.py   TUS esqueletos: enunciado + firma + raise NotImplementedError
├── tests/test_pXX.py   tests (enunciado, bordes, rendimiento) + tests/_gym.py (utilidades)
└── AUTHORING.md        convenciones para añadir o revisar problemas
../99_solutions_locked/coding/   soluciones y pistas (🔒)
```

## Catálogo

**Bloque A — 25 algoritmos troncales**

| Tema | Problemas |
| :--- | :--- |
| Arrays / Hashmaps (5) | p01 Two Sum · p02 Group Anagrams · p03 Top K Frequent · p04 Product Except Self · p05 Longest Consecutive |
| Two Pointers / Sliding Window (4) | p06 3Sum · p07 Container With Most Water · p08 Longest Substring No Repeat · p09 Minimum Window |
| Stacks / Queues / Heaps (4) | p10 Valid Parentheses · p11 Daily Temperatures · p12 Kth Largest (stream) · p13 Median Finder |
| Binary Search (3) | p14 Rotated Search · p15 Koko Eating Bananas · p16 TimeMap |
| Trees / Graphs / BFS / DFS / Topo (6) | p17 Level Order · p18 Validate BST · p19 Islands · p20 Course Schedule II · p21 Network Delay (Dijkstra) · p22 Word Ladder |
| Intervals / Greedy (3) | p23 Merge Intervals · p24 Meeting Rooms II · p25 Gas Station |

**Bloque B — 13 problemas aplicados a sistemas / AI Infra**

| Id | Problema | Por qué sale en entrevistas |
| :-- | :--- | :--- |
| p26 | Token bucket / sliding window rate limiter (thread-safe) | Rate limiting por tokens en gateways de inferencia |
| p27 | LRU con TTL y métricas de hit-rate | Cachés de resultados, prefix/KV, configuración |
| p28 | Consistent hashing con nodos virtuales | Enrutado prefix-aware hacia réplicas con caché caliente |
| p29 | Mini continuous batching scheduler | Presupuesto de tokens por paso + bloques de KV-cache |
| p30 | Parser streaming de logs + p50/p95/p99 en O(1) de memoria | `nvidia-smi`/XID/Nginx masivos |
| p31 | Worker pool `asyncio` con backpressure, timeouts y shutdown | Servicios concurrentes robustos |
| p32 | Detector de stragglers (ventana deslizante) | Telemetría de clúster GPU |
| p33 | Merge de K streams de logs por timestamp | Observabilidad y `heapq` |
| p34 | DAG de jobs: ciclos, niveles y ejecución paralela | Orquestación de pipelines |
| p35 | Retry con backoff exponencial + full jitter + circuit breaker | Fiabilidad de clientes y thundering herd |
| p36 | Ciclo de vida de un job: submit idempotente, reintentos, preemption y cancelación | API/SDK de una plataforma *self-service* de training |
| p37 | Reparto justo multi-recurso: Dominant Resource Fairness | Multi-tenancy y *fair sharing* de GPU/CPU/memoria |
| p38 | Admisión con cuotas, préstamo y recuperación (estilo Kueue) | Colas y cuotas por equipo en Kubernetes con GPU |

## Cómo practicar (método de 25 minutos)

1. **0–3 min:** relee el enunciado, escribe 2–3 ejemplos propios y los **casos borde** (vacío, duplicados, límites). Pregunta la complejidad objetivo.
2. **3–8 min:** piensa en voz alta (sin teclado): fuerza bruta → observación → estructura de datos. Escribe la complejidad.
3. **8–20 min:** implementa y valida. Después del 1.er fallo, **lee el mensaje**: dice entrada, esperado y obtenido.
4. **20–25 min:** revisa nombres, bordes y complejidad; explica el resultado en voz alta como si hubiera un entrevistador.
5. Si te bloqueas, usa las pistas por orden. Todo lo resuelto «con ayuda» se repite a los +2, +7 y +21 días.

## Mantenimiento

```bash
python run_gym.py --audit              # soluciones: 100 % ok (×3, sin intermitencias) · esqueletos: todos NotImplementedError
python run_gym.py --audit --only p05   # un solo problema
```

Para añadir o modificar un problema, sigue [`AUTHORING.md`](AUTHORING.md). El campus web genera sus datos con `tools/gym_web.py`
(lo invoca `tools/build_site.py`).
