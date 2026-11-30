# AI Infra Bootcamp · Preparación intensiva de entrevistas Senior (AI Infrastructure / ML Platform / GPU SRE)

**Objetivo:** pasar las rondas de entrevista Senior de **AI Infrastructure** en Nebius y otros proveedores europeos de AI Cloud (remoto).
**Fecha límite:** 1 de marzo de 2027. **Tiempo disponible:** bloques de 20–45 min diarios + sprint intensivo de 14 días en Navidades.
Todo está preparado ("turnkey") para que el 100 % del tiempo sea **practicar y pensar**, y el 0 % configurar herramientas.

!!! tip "Dos formas de estudiar (misma práctica, mismo progreso)"
    - **Campus web** (PC o móvil): [Coding Gym en vivo](../docs/campus/bootcamp/gym.md) con editor, validación automática, pista a los 3 fallos y
      documentación oficial enlazada en cada ejercicio. Las guías se leen cómodamente en el móvil.
    - **Local** (PC con teclado): `python3 run_gym.py --next` / `--test pXX` / `--timer 25` en [`01_coding_gym/`](01_coding_gym/README.md),
      con cronómetro y actualización automática de [`PROGRESS.md`](PROGRESS.md).

## 1. Reglas del juego

1. **Sin IA mientras practicas.** El objetivo es recuperar el músculo de programar y depurar en vivo. Solo enunciado, SDK y documentación oficial
   (cada ejercicio enlaza la suya; no necesitas Google).
2. **Anti-spoiler.** Los ejercicios (`01_coding_gym/`, `02_linux_fire_drills/`) solo traen enunciado, esqueleto con `raise NotImplementedError` y tests.
   Las soluciones viven **únicamente** en `99_solutions_locked/` (no abrir antes de intentarlo). En la web, la pista 1 se desbloquea tras 3 intentos
   fallidos, la pista 2 tras 4 y la solución tras 5 (y haber visto las dos pistas); ver la solución marca el ejercicio como «con ayuda».
3. **Disco:** `C:` tiene < 2 GiB libres. Nada de modelos grandes ni cachés en `C:`; todo en `D:` y < 3 GiB en total.
   Antes de ejecutar nada en la consola de Windows: `export TMP=/d/tmp/bootcamp TEMP=/d/tmp/bootcamp` (Git Bash) o
   `$env:TMP="D:\tmp\bootcamp"; $env:TEMP="D:\tmp\bootcamp"` (PowerShell), y `pip install --no-cache-dir`.
4. **Coste 0 € en local** (CPU/RAM, simuladores: KWOK, GPUs falsas, Slurm en Docker). Las prácticas de GPU de datacenter (vLLM, NCCL 2×GPU) son
   *kits* de un comando para alquilar **2–4 h** de instancia cloud cuando hayas completado su preparación local.
5. **Datos reales:** nada de resultados simulados en lo que publiques (README/CV). Los números de tus kits cloud deben salir de ejecuciones reales.

## 2. Mapa maestro

!!! abstract "Dentro del Máster: Módulo 5 · Practicum"
    El Bootcamp es el **Practicum** del [Plan de Estudios](../docs/temario/04-plan-de-estudios-master.md). Para no duplicar contenido, sus labs locales y
    kits cloud viven **dentro de los labs del Curso 1** (tabla siguiente) y las guías móviles son **fichas de repaso** que enlazan su unidad canónica.
    El Coding Gym (Bloque A) y la chuleta Linux forman el **Módulo 0 · Nivelación**.

| Carpeta | Qué contiene | Entorno | Estado |
| :--- | :--- | :---: | :---: |
| [`00_study_guides_mobile/`](00_study_guides_mobile/01_llm_serving_internals.md) | 6 guías densas en micro-lecturas de 15–20 min con autoevaluación | 📱 móvil | ✅ |
| [`01_coding_gym/`](01_coding_gym/README.md) | 38 problemas (25 algoritmos + 13 de sistemas/AI Infra) con tests, CLI y cronómetro | 💻 local / 🌐 web | ✅ |
| [`02_linux_fire_drills/`](02_linux_fire_drills/README.md) | 8 averías Linux/redes reales en Docker para troubleshooting en vivo (`drill.sh start/check/reset`) | 💻 local (Docker) | ✅ (07: verificar con la imagen base) |
| [`b5_4_k8s_gpu_lab/`](../b5_4_k8s_gpu_lab/README.md) (Curso 1, B5.4) | `kind` + KWOK (nodos GPU falsos) + Kueue + simulador DCGM/XID + controlador de auto-remediación (ejercicio) | 💻 local (< 4 GB RAM) | 🟡 smoke ✅, clúster sin ejecutar |
| [`b5_5_slurm_lab/`](../b5_5_slurm_lab/README.md) (Curso 1, A5) | Slurm multinodo en Docker con GRES de GPU simulado y 5 ejercicios | 💻 local | 🟡 smoke ✅, sin ejecutar |
| [`b5_6_ml_platform_lab/`](../b5_6_ml_platform_lab/README.md) (Curso 1, A6) | Plataforma ML *self-service*: API FastAPI + SDK, torchrun elástico en CPU, Ray Train, RayJob + Kueue, ejercicios | 💻 local (CPU) | 🟡 local ✅, RayJob en `kind` sin ejecutar |
| [`b2_2_vllm_vs_sglang/`](../b2_2_vllm_vs_sglang/README.md) (Curso 1, B2.2) | se amplía con el kit: vLLM + barrido de concurrencia + Prometheus/Grafana (1×L40S/A100, ~10–15 €) | ☁️ cloud, 1 tarde | ⬜ Fase 5 |
| [`b4_4_nccl_tests/`](../b4_4_nccl_tests/README.md) (Curso 1, B4.4) | `nccl-tests` + parser `algbw/busbw` + gráfica P2P on/off (≥ 2 GPUs, ~1 h) | ☁️ cloud, 1 h | 🟡 kit listo (smoke ✅) |
| [`07_system_design_nebius/`](07_system_design_nebius/README.md) | 5 cuadernos de 60 min (enunciado + plantilla en blanco) + método por fases + rúbrica de mock | 📱/💻 | ✅ |
| [`08_career_packaging/`](08_career_packaging/README.md) | Borrador del README de `Logfit` (con datos de Barnes-Hut del TFG a confirmar) y bullets de CV en inglés | 💻 | ✅ (rellenar huecos) |
| `99_solutions_locked/` | Soluciones y pistas escalonadas (**no abrir antes de intentarlo**) | 🔒 | ✅ (coding) |

Estado en vivo y métricas: [`PROGRESS.md`](PROGRESS.md).

## 3. Guías de estudio móvil (Fase 1)

Orden recomendado (una micro-lectura por bloque de 20 min; cada una termina con autoevaluación tipo entrevista):

1. [`01_llm_serving_internals.md`](00_study_guides_mobile/01_llm_serving_internals.md) — prefill/decode, roofline, KV-cache, PagedAttention, continuous batching, SLA y réplicas.
2. [`02_distributed_and_nccl.md`](00_study_guides_mobile/02_distributed_and_nccl.md) — DP/TP/PP/EP/ZeRO, colectivas NCCL, `algbw` vs `busbw`, NVLink/PCIe/InfiniBand.
3. [`03_gpu_reliability_xid_dcgm.md`](00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md) — XID, DCGM, health checks, cordon/drain, stragglers.
4. [`04_k8s_and_slurm_for_ai.md`](00_study_guides_mobile/04_k8s_and_slurm_for_ai.md) — GPU Operator, DRA, MIG vs time-slicing, gang scheduling, checkpoints.
5. [`05_linux_networking_sre_cheatsheet.md`](00_study_guides_mobile/05_linux_networking_sre_cheatsheet.md) — chuleta de consola en vivo por síntoma → comando.
6. [`06_interview_cheat_numbers.md`](00_study_guides_mobile/06_interview_cheat_numbers.md) — los números que hay que saberse y cuentas de servilleta.
7. [`07_ray_flyte_ml_platform.md`](00_study_guides_mobile/07_ray_flyte_ml_platform.md) — Ray y KubeRay, Flyte, torchrun elástico y cómo diseñar la API/SDK de una plataforma *self-service*.
8. [`08_multitenancy_isolation_cost.md`](00_study_guides_mobile/08_multitenancy_isolation_cost.md) — tenancy en Kubernetes, aislamiento, MPS y DRF, modelo de coste de OpenCost (teoría) y métricas por equipo.

## 4. Calendario hasta el 1 de marzo

| Fase | Fechas | Ritmo | Foco |
| :--- | :--- | :--- | :--- |
| **Pre-sprint** | 30 nov – 19 dic | 20–45 min/día | 1 micro-lectura **o** 1–2 problemas del Bloque A al día; empezar por la guía 05 y la 06 |
| **Sprint de Navidades** | 20 dic – 2 ene | 3–4 h/día (14 días, plan abajo) | Todo el Bloque B, fire drills, labs locales y system design |
| **Ráfaga cloud** | ene (tras el `[PREP]` local) | 1 tarde (vLLM) + 1 h (NCCL) | Resultados reales para el portfolio; **apagar la instancia al terminar** |
| **Post-sprint** | 3 ene – 28 feb | 3 bloques/semana + 1 mock/semana | Repetición espaciada de lo fallado, mocks cronometrados, packaging de CV/GitHub |
| **Entrevistas** | hasta 1 mar | — | Repaso de cifras (guía 06) y *fire drills* en frío |

Regla de repetición espaciada: todo ejercicio resuelto «con ayuda» (🟠) o con más de 5 intentos se repite a los **+2, +7 y +21 días**.

## 5. Plan diario de Navidades (14 días)

Estructura de cada día (~3–4 h; ajústala, pero no te saltes el bloque de lectura ni el de práctica sin ayuda):
**☀️ Código** (90 min, 2–3 problemas con `--timer 25`) · **📱 Lectura** (40 min, 2 micro-lecturas) · **🛠️ Lab/Drill** (60–90 min) · **🌙 Repaso** (20 min: flashcards, errores del día).

| Día | Fecha | ☀️ Código (Coding Gym) | 📱 Lectura (guías) | 🛠️ Lab / Drill / Diseño |
| :-: | :-- | :-- | :-- | :-- |
| 1 | dom 20 dic | p01 Two Sum · p02 · p10 *(calentamiento + método de los 25 min)* | 05 · USE method y «primeros 5 min» | Fire drill 01 (OOM cgroup) y 02 (fd exhaustion) |
| 2 | lun 21 | p03 · p04 · p05 | 01 · prefill/decode, roofline, KV-cache | Fire drill 03 (DNS/ruta) |
| 3 | mar 22 | p06 · p07 · p08 | 01 · PagedAttention, continuous batching, prefix cache, SLA | Fire drill 04 (CPU/strace) |
| 4 | mié 23 | p09 · p11 · p12 | 02 · DP/TP/PP/EP/ZeRO | Lab K8s: `setup_cluster.sh` + ejercicios 1–2 (gang, preemption) |
| 5 | jue 24 | p13 · p14 · p15 *(Nochebuena: día ligero, 2 h)* | 02 · colectivas NCCL, `algbw`/`busbw` | Lab K8s: ejercicio 3 (topology spread) |
| 6 | vie 25 | p16 · p17 · p18 | 03 · XID, DCGM, health checks | Lab K8s: ejercicios 4–6 (XID 79, PromQL, post-mortem) |
| 7 | sáb 26 | **Mock 1 (45 min):** 2 problemas aleatorios sin pausa (`--next` desde p19/p20) | 04 · K8s vs Slurm, GPU Operator | Revisión de errores de la semana (🟠 y fallos) |
| 8 | dom 27 | p21 · p22 · p23 | 04 · DRA, MIG vs time-slicing, gang/Kueue | Lab Slurm: ejercicios 1–3 |
| 9 | lun 28 | p24 · p25 · p26 *(rate limiter)* | 04 · checkpoints y almacenamiento | Lab Slurm: ejercicios 4–5 · Fire drills 05–06 |
| 10 | mar 29 | p27 · p28 | 06 · números y cuentas de servilleta | System design `sd_01` (60 min, primero en blanco) · Fire drills 07–08 |
| 11 | mié 30 | p29 *(continuous batching)* · p30 | 06 · ejercicios de servilleta (sin calculadora) | System design `sd_02` |
| 12 | jue 31 | p31 · p32 | 03 · repaso de XID + stragglers | System design `sd_03` · preparar kit vLLM (`[PREP]` en local) |
| 13 | vie 1 ene | p33 · p34 · p35 *(día ligero)* | 02 · repaso topologías rail-optimized | System design `sd_04` · decidir fecha de la ráfaga cloud |
| 14 | sáb 2 ene | **Mock completo (3 h):** 2 problemas del Bloque B + 1 system design + 1 fire drill, con rúbrica | Repaso de «Trampas de entrevista» | Retro: qué repetir (+2/+7/+21 días) y borrador de CV/Logfit |

Cuando completes una unidad, márcala en [`PROGRESS.md`](PROGRESS.md) (en la web se guarda sola en tu navegador).

## 6. Entorno rápido

```bash
# Windows (Git Bash) — desde ai_infra_bootcamp/01_coding_gym/
export TMP=/d/tmp/bootcamp TEMP=/d/tmp/bootcamp
python run_gym.py --list          # en Linux/macOS: python3
python run_gym.py --next          # enunciado + documentación oficial del siguiente problema
python run_gym.py --test p01      # valida tu código
python run_gym.py --timer 25      # bloque cronometrado; registra minutos en PROGRESS.md
```

Mantenimiento (no necesario para estudiar): `python run_gym.py --audit` comprueba que cada solución pasa el 100 % de sus tests y que cada esqueleto falla limpiamente con `NotImplementedError`.
