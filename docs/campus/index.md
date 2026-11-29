<div class="campus-hero">
  <span class="campus-badge">Campus Virtual · AI Infra · Agentic MLOps · Edge-AI</span>
  <h1>Arquitectura del Campus y Rutas de Estudio</h1>
  <p>Tres especializaciones técnicas diseñadas sobre un <strong>Tronco Común de 6 pilares</strong>, combinando micro-sprints de 20 minutos, laboratorios reproducibles en local/móvil y manuales PDF compilados en Typst.</p>
</div>

## Plan de Estudios: un único Máster

Todo el campus es **un solo plan de estudios** con módulos y asignaturas: cada tema tiene una fuente canónica y el resto la enlaza.
Detalle completo, registro de solapes y orden recomendado en el [Plan de Estudios (Máster)](../temario/04-plan-de-estudios-master.md).

```mermaid
flowchart TB
    M0["M0 · Nivelación<br/>Linux/SRE · Algoritmia (Coding Gym) · Método"] --> M1["M1 · Tronco Común<br/>TC1 Rendimiento GPU · TC2 Física de la inferencia<br/>TC3 Metodología y evals · TC4 Observabilidad, SRE y economía"]
    M1 --> A["M2 · Especialidad A · AI Infrastructure & GPU (Curso 1)"]
    M1 --> B["M3 · Especialidad B · Agentic MLOps (Curso 2)"]
    M1 --> C["M4 · Especialidad C · Edge-AI y kernels (Curso 3)"]
    A <-.->|"kernels y cuantización compartidos"| C
    A & B & C --> P["M5 · Practicum · Bootcamp de entrevistas<br/>coding de sistemas · troubleshooting · system design · portfolio"]
    P --> TFM["TFM · proyecto de portfolio"]
```

## Elige tu Itinerario o Sección

<div class="grid cards" markdown>

-   **🎓 Plan de Estudios (Empezar aquí)**

    ---

    Módulos, asignaturas, horas estimadas, **fuente canónica de cada tema** y orden recomendado de estudio.

    [Ver el Plan de Estudios →](../temario/04-plan-de-estudios-master.md)

-   **🧭 Tronco Común**

    ---

    Los **6 pilares transversales**, matriz de **lo común vs. lo específico** entre los 3 cursos y el Sistema Operativo de **20 minutos**.

    [Ir al Tronco Común →](tronco-comun.md)

-   **⚙️ Curso 1 · AI Infrastructure & GPU**

    ---

    5 bloques (`B1`–`B5`, 20 unidades): memoria HBM, CUDA C++, `nsys`/`ncu`, vLLM/SGLang, FP8, DeepSeek MoE, NCCL y K8s GPU.

    [Entrar al Curso 1 →](curso1/index.md)

-   **🤖 Curso 2 · Agentic Platform MLOps**

    ---

    4 bloques (`B1`–`B4`, 12 unidades): Databricks Mosaic AI, MLflow 3, Unity Catalog, evals agénticas, RAG, Seldon/Istio/Argo, Crossplane y SRE.

    [Entrar al Curso 2 →](curso2/index.md)

-   **📱 Curso 3 · Edge-AI Sub-2-Bit & Kernels**

    ---

    7 módulos (`E0`–`E6`, 33 sprints a `0 €`): `Qwen3.5-2B` → `Gemma 4 E2B`, Hadamard+GPTQ CPU, CUDA `sm_61` + Vulkan GLSL, `< 8 W` y Dossier UMA.

    [Entrar al Curso 3 →](curso3/index.md)

-   **📚 Biblioteca PDF & Progreso**

    ---

    Descarga los manuales de nivel Máster en **PDF** (y código fuente Typst), marca unidades completadas en los 3 cursos y genera bloques **Handover**.

    [Biblioteca PDF](biblioteca-pdf.md) · [Mi Progreso](progreso.md)

-   **🏋️ Practicum · Bootcamp de entrevistas**

    ---

    Coding Gym en vivo (35 problemas con tests en el navegador), fichas de repaso para el móvil y plan intensivo de 14 días.

    [Coding Gym →](bootcamp/gym.md) · [Plan del Bootcamp](../../ai_infra_bootcamp/README.md)

</div>

## Convenciones de Ejecución y Hardware

!!! warning "Reglas de Oro del Laboratorio ([`AGENTS.md`](../../AGENTS.md))"
    - **Hardware local de referencia:** **NVIDIA GTX 1050 (Pascal `sm_61`, 2 GB VRAM)** + PC CPU (`16 GB+` RAM) + móvil Android (`ARM64 NEON` + Vulkan). En Curso 1 todo experimento local usa tensores `< 256 MB`; en Curso 3 los modelos 2B sub-2-bit (`< 1 GB`) caben enteros en VRAM local (`0 €`).
    - **Sin Triton / FP8 / multi-GPU en Pascal:** las prácticas datacenter de Curso 1 siguen el protocolo `[PREP]` (código y tests listos a `0 EUR` en local) antes de alquilar GPU `[CLD]` (`L4`, `L40S`, `H100`).
    - **Auto-kill obligatorio en Cloud:** lo primero al arrancar cualquier VM de GPU en cloud es `sudo shutdown -h +90`.
    - **Cero cifras inventadas:** todas las métricas de [Informe de Resultados](../../INFORME_RESULTADOS.md) salen de ejecuciones reales guardadas en `artifacts/`.

## Modalidades de Micro-Sprint (20 minutos)

| Etiqueta | Significado | Entorno | Qué haces en 20 min |
| :--- | :--- | :--- | :--- |
| <span class="campus-pill pill-mob">[MOB]</span> | Lectura y diseño | Móvil / tablet | Docs oficiales, ADRs, matemáticas en papel (Roofline, KV, base-3, Hadamard) |
| <span class="campus-pill pill-loc">[LOC]</span> | Laboratorio local | GTX 1050 / Docker / Kind / CPU | Scripts `run.sh`, CUDA `nvcc`, `kv_calc.py`, MLflow/OpenSearch local |
| <span class="campus-pill pill-loc-pc">[LOC-PC]</span> | PC local (Curso 3) | CPU 16GB+ RAM / GTX 1050 `sm_61` | PTQ+Hadamard+GPTQ en CPU, `llama-bench`, `nsys` en `gemv_ternary.cu` y Vulkan |
| <span class="campus-pill pill-loc-and">[LOC-AND]</span> | Móvil Android (Curso 3) | Termux ARM64 NEON + Vulkan + `sysfs` | Telemetría `mWh/token`, shaders Vulkan *zero-copy* y servidor local `< 8 W` |
| <span class="campus-pill pill-agent">[AGENT]</span> | Delegación controlada | Agente de código + tests obligatorios | Boilerplate de medición, harness `hadamard`/`gptq` o portado GLSL vía Pre-Flight |
| <span class="campus-pill pill-prep">[PREP]</span> | Pre-Flight sin GPU | Portátil / CI offline | Dejar arnés, métricas Prometheus y tests listos antes de alquilar cloud |
| <span class="campus-pill pill-cld">[CLD]</span> | Ráfaga GPU Cloud | L4 / L40S / 2–8×H100 | Ejecutar benchmarking ya preparado (`ncu`, `vLLM`, FP8, `nccl-tests`) |
| <span class="campus-pill pill-lab">[LAB]</span> | Sandbox 0 € | Databricks Free/Trial · Colab T4 (E6) | Unity Catalog / MLflow Registry (`C2`) o experimento bonus QAT STE+KL (`C3-E6`) |
