# AGENTS.md

Guía para agentes de código (Claude Code, Gemini CLI, Codex, Copilot…) y para personas que trabajen en este repositorio.
`CLAUDE.md` y `GEMINI.md` apuntan a este archivo: **esta es la única fuente de instrucciones**.

## 1. Qué es este repositorio

Learning path con **tres itinerarios** sobre un tronco común: **Curso 1 · AI Infrastructure** (GPU, inferencia y benchmarking de clústeres), **Curso 2 · Enterprise Agentic MLOps** (Databricks, MLflow, Unity Catalog, evals, Kubernetes/GitOps y SRE) y **Curso 3 · Edge-AI Sub-2-Bit & Kernels Portables** (extensión `B3-Edge`, cuyo repo compañero es `edge-ternary-lab`), con prácticas reproducibles.
Los temarios se escriben en Typst (fuente única, ver sección 7): [`c1_playbook.typ`](docs/pdf/sections/c1_playbook.typ) (Curso 1, [web](https://campus.theunixroot.dev/docs/temario/00-master-playbook/)), [`c2_playbook.typ`](docs/pdf/sections/c2_playbook.typ) (Curso 2, [web](https://campus.theunixroot.dev/docs/temario/01-agentic-mlops-playbook/)), [`00_tronco_itinerarios.typ`](docs/pdf/sections/00_tronco_itinerarios.typ) (Tronco Común, [web](https://campus.theunixroot.dev/docs/temario/02-tronco-comun-y-itinerarios/)), [`c3_playbook.typ`](docs/pdf/sections/c3_playbook.typ) (Curso 3, [web](https://campus.theunixroot.dev/docs/temario/03-edge-ai-ternary-playbook/)) y [`00_plan_estudios.typ`](docs/pdf/sections/00_plan_estudios.typ) (Plan de Estudios del máster, [web](https://campus.theunixroot.dev/docs/temario/04-plan-de-estudios-master/)). El [`README.md`](README.md) es su índice,
con enlaces a cada práctica y manual PDF. Los resultados medidos están en [`INFORME_RESULTADOS.md`](INFORME_RESULTADOS.md).
Se publica como sitio de GitHub Pages con **MkDocs Material** (ver `mkdocs.yml` y la sección 7).

## 2. Hardware: local frente a cloud

| Entorno | GPU | Arquitectura | VRAM | Se usa para |
| :--- | :--- | :--- | :---: | :--- |
| **Local (portátil)** | **NVIDIA GeForce GTX 1050** | Pascal, `sm_61` | **2 GB** | Prácticas `[LOC]`: B1.1, B1.2, B1.3, B2.1, B2.3 (simulador), B5.1 |
| **Cloud** | **L4** | Ada, `sm_89` | 24 GB | B1.4 (Triton + `ncu`), pruebas ligeras |
| **Cloud** | **L40S** | Ada, `sm_89` | 48 GB | B2.2, B2.4, B3.x (FP8, un solo nodo) |
| **Cloud** | **H100** (1x, 2x–8x) | Hopper, `sm_90` | 80 GB | B3.x, B4.3, B4.4, B5.2, B5.3 (NVLink, multi-GPU) |
| **Cloud (Modal)** | **L4 / L40S / H100 / H200** | Ada / Hopper | 24–141 GB | B3.5 (escalera Qwen4): entrenamiento, carril generativo y servido, con el crédito Starter (30 $/mes) |

Reglas que se derivan de esto:

- **Todo lo local debe caber en 2 GB de VRAM.** Tensores < 256 MB (por defecto 2048×2048 FP32 = 16 MiB). No lances nada que haga OOM.
- La GTX 1050 **no** soporta Triton, `ncu` moderno, FlashAttention/FlashInfer/TensorRT-LLM, FP8 ni multi-GPU (exigen `sm_70`+ según la herramienta; Triton oficial y FlashAttention, `sm_80`+; FP8, `sm_89`+).
  Esas unidades son `[PREP]` (se prepara en local, 0 €) + `[CLD]` (ráfaga en cloud). **No alquiles una GPU sin haber completado su `[PREP]`.**
- En cloud, lo primero en la VM: `sudo shutdown -h +90` (auto-kill). Nunca dejes una GPU encendida. En Modal (sin VM) el equivalente es el `timeout` del job y `scaledown_window`.
- Para compilar para cloud, el runner de B1.2 y el `Dockerfile` aceptan `CUDA_ARCH` (`sm_89` L4/L40S, `sm_90` H100, `sm_61` por defecto).

## 3. Cómo ejecutar las prácticas

Todas las prácticas tienen `run.sh` (bash, idempotente) con `--smoke-test` (< 30 s) y escriben resultados reales en `artifacts/`.
Usa **una sola venv en la raíz del repo**: `.venv` (Windows) o `.venv-linux` (Docker/Linux). No crees otras.

### 3.1 Windows (nativo)

Requisitos: driver NVIDIA, Python 3.11, **Git Bash** (los `run.sh` son bash) y, para `nvcc`, CUDA Toolkit 12.6 + Visual Studio Build Tools (MSVC).

```bash
python -m venv .venv && .venv/Scripts/activate
pip install torch numpy huggingface_hub --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
mkdir -p .venv/bin && printf '#!/usr/bin/env bash\nexec "$(dirname "$0")/../Scripts/python.exe" "$@"\n' > .venv/bin/python3 && chmod +x .venv/bin/python3
export PATH="$PWD/.venv/bin:$PATH"            # los run.sh buscan `python3`
(cd b1_1_strides && ./run.sh --smoke-test)    # B1.1
(cd b2_1_kv_cache && ./run.sh)                # B2.1
bash b2_2_vllm_vs_sglang/run_compare.sh --dry-run   # B2.2 [PREP] sin GPU
```

- **B1.3 con nsys real:** instala Nsight Systems nativo de Windows (2024.5.1 o similar; tiene soporte Pascal) y ejecuta con el
  intérprete real, porque `nsys.exe` no puede lanzar un script bash:
  `PYTHON_BIN="$PWD/.venv/Scripts/python.exe" PATH="<ruta a nsys>:$PATH" ./run.sh` (en `b1_3_profiling/`). El runner usa `--trace=cuda,nvtx` en Windows.
- **B1.2 (CUDA C++):** requiere `nvcc` y `cl.exe` en el entorno (abre una consola "x64 Native Tools" o carga `vcvars64.bat`). El `run.sh` no está
  probado en Windows nativo; el camino verificado es Docker (3.4). Los `*.cu` compilan con MSVC.
- Python nativo de Windows no entiende rutas estilo `/d/...` dentro de `python -c "…"`: pasa rutas por argumentos.

### 3.2 Linux (nativo)

Requisitos: driver NVIDIA, CUDA Toolkit 12.6 (`nvcc`), Nsight Systems, `linux-tools` (`perf`) y Python 3.10+.

```bash
python3 -m venv .venv-linux && source .venv-linux/bin/activate
pip install torch numpy huggingface_hub --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
(cd b1_1_strides && ./run.sh --smoke-test)
(cd b1_2_cuda_gemm && ./run.sh --smoke)       # --full para el benchmark completo
(cd b1_3_profiling && ./run.sh)               # nsys (cuda,nvtx,osrt) y perf si están en el PATH
(cd b2_1_kv_cache && ./run.sh)
```

Es el entorno de referencia para `nsys`, `ncu` y `perf` completos. No se ha probado en un Linux nativo con la GTX 1050 (el portátil es Windows);
sí en contenedor Linux (ver 3.4) y se espera en las VM cloud.

### 3.3 Windows Subsystem for Linux 2 (WSL2)

Requisitos: driver NVIDIA **de Windows** (no instales driver dentro de WSL), CUDA Toolkit para WSL (sin driver) o la imagen Docker, Python 3.10+.
Los comandos son los de Linux (3.2). Es el entorno donde `nvcc` y PyTorch funcionan con la GPU y donde corre Docker Desktop.

- ✅ `nvcc`, PyTorch con CUDA, `run.sh` de B1.1, B1.2, B2.1.
- ❌ **`nsys`**: captura pero no puede importar la traza con esta GPU (`Unrecognized GPU UUID`); usa Nsight Systems nativo de Windows.
- ❌ **`perf`**: no hay paquete `linux-tools` para el kernel de WSL2.

### 3.4 Docker (recomendado para CUDA C++ y para cloud)

Imagen con `nvcc`, cuBLAS, `nsys`, `ncu`, `perf` y Python (`Dockerfile`; requiere NVIDIA Container Toolkit, ya incluido en Docker Desktop/WSL2).

```bash
# Local (GTX 1050): imagen ligera, torch en la venv montada (.venv-linux)
docker build -t ai-infra-study:cuda12.6 --build-arg INSTALL_TORCH=0 .
docker run --rm --gpus all -v "$PWD":/work ai-infra-study:cuda12.6 bash -c "cd b1_2_cuda_gemm && ./run.sh --full"
# Cloud: autocontenida (torch dentro) y arquitectura de la GPU
docker build -t ai-infra-study:cloud --build-arg CUDA_ARCH=sm_90 .      # sm_89 para L4/L40S
```

### 3.5 Entorno sin GPU NVIDIA (Termux / móvil / CI solo CPU)

Si trabajas desde Termux/Android para revisar temario, compilar manuales Typst o validar `AI-infra-study` (las prácticas CUDA/GPU de Curso 1 pertenecen a PC/Cloud; para el repo compañero **`edge-ternary-lab` del Curso 3**, las corridas `[LOC-AND]` de `llama.cpp` ARM64 NEON/Vulkan y telemetría `sysfs` sí se ejecutan en Termux en ese repositorio separado):

- **Prohibido ejecutar código GPU/CUDA de `AI-infra-study` aquí** (`nvcc`, `nsys`, `perf` o benchmarks PyTorch CUDA). No sobrescribas los artefactos reales de `artifacts/` medidos en la GTX 1050.
- Solo se ejecutan validaciones offline en CPU/Python puro y comprobaciones de sintaxis:
  ```bash
  python3 -m unittest discover -s tests -v
  (cd b2_1_kv_cache && ./run.sh)
  bash b2_2_vllm_vs_sglang/run_compare.sh --dry-run
  ```

## 4. Qué herramienta está disponible en cada sistema

✅ funciona · ❌ no disponible o no funciona · ⚠️ con limitaciones · ➖ no aplica. Columnas de la GTX 1050 local; "Cloud" es L4/L40S/H100 con Linux nativo.

| Herramienta | Windows | Linux nativo | WSL2 | Docker (WSL2) | Cloud |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch + CUDA (B1.1, B2.1) | ✅ | ✅ | ✅ | ✅ | ✅ |
| `nvcc` / CUDA C++ (B1.2) | ⚠️ necesita MSVC; `run.sh` sin probar | ✅ | ✅ | ✅ (verificado) | ✅ |
| `nsys` con traza CUDA (B1.3) | ✅ nativo (`cuda,nvtx`) | ✅ (`cuda,nvtx,osrt`) | ❌ no importa la traza | ❌ (igual que WSL2) | ✅ |
| `perf` (flamegraphs CPU) | ❌ solo Linux | ✅ | ❌ sin `linux-tools` | ❌ | ✅ |
| `torch.compile` / Triton (B1.4) | ❌ en la 1050 (`sm_61 < 7.0`) | ❌ en la 1050 | ❌ en la 1050 | ❌ en la 1050 | ✅ |
| Nsight Compute `ncu` moderno | ❌ en la 1050 | ❌ en la 1050 | ❌ | ❌ | ✅ |
| FlashAttention / FlashInfer / TRT-LLM / SGLang | ❌ (`sm_80+`) | ❌ en la 1050 | ❌ | ❌ | ✅ |
| FP8 nativo (Transformer Engine) | ❌ (`sm_89/90`) | ❌ | ❌ | ❌ | ✅ L40S/H100 |
| Multi-GPU, NCCL, NVLink (B4.x, B5.x) | ➖ 1 GPU | ➖ 1 GPU | ➖ 1 GPU | ➖ 1 GPU | ✅ 2–8x H100 |
| `bash` para los `run.sh` | ⚠️ solo Git Bash/WSL | ✅ | ✅ | ✅ | ✅ |

## 5. Convenciones obligatorias

1. **Nunca generes resultados simulados.** Las cifras de `artifacts/` y de los README deben salir de ejecuciones reales. Si una herramienta no está
   disponible, el runner avisa y no inventa trazas ni tablas (ya se eliminaron los modos que fabricaban datos).
2. **Secretos:** nunca subas claves, tokens ni `.env`. Los `.nsys-rep` están en `.gitignore` porque **embeben las variables de entorno** del
   proceso trazado. Antes de publicar, revisa con `gitleaks detect --source . --log-opts="--all"`.
3. **Sin gasto implícito:** no añadas workflows de CI (salvo `pages.yml`) ni scripts que llamen a servicios cloud de pago sin que se pida expresamente.
4. **Finales de línea LF** en `*.sh`, `*.py`, `*.cu`, `Makefile`, `Dockerfile` (`.gitattributes`). Los `.sh` se ejecutan en Linux.
5. **Cuidado con el disco:** Docker Desktop guarda sus datos en `C:`. Descarga y compila en `D:`, usa `pip --no-cache-dir`, borra zips y no
   dejes contenedores corriendo. No ejecutes `docker system prune` ni borres imágenes que no sean tuyas.
6. **Una venv por entorno en la raíz** (`.venv`, `.venv-linux`), fuera del control de versiones.
7. **Commits:** mensajes convencionales (`fix(b1.3): …`, `docs: …`), un commit por tema. No hagas push sin que se pida.
8. **Fuentes y veracidad del temario (todos los cursos):** toda afirmación técnica con cifras, nombres de API/atributos, privilegios o licencias debe poder rastrearse a documentación oficial enlazada o a una medición en `artifacts/`. Los datos hipotéticos de ejercicios se marcan como *ilustrativos*. Antes de fijar un nombre de API, atributo o versión (MLflow, OpenTelemetry GenAI, Crossplane, Seldon, `llama.cpp`…) comprueba la versión vigente: cambian rápido. Un contenido generado por IA no cuenta como fuente.
9. **Disciplina de GPU de pago (Scaleway):** un paso de pago a la vez; antes de cada `-Up` ejecutar el preflight gratuito (`python infra/scaleway-train/preflight_paid_run.py`: Gate 0 en CUDA local con backend `torch` y con `fla_stub`, tests y bundle; `run.ps1 -Job klqat -Up` se niega sin el) y leer [`infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md`](infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md). Tras un fallo: destruir primero (0 servidores/volumenes/IPs verificado por API), analizar despues, anotar el incidente en ese documento y pedir OK antes de reintentar. En PowerShell 5.1 no encadenar `2>&1` a `run.ps1`/`terraform`. El estado de entrenamiento se guarda siempre en el bucket (`KEEP_STATE=full` por defecto, con Adam) y `-ClearOut`/`-PurgeBucket` no lo borran sin `-PromoteState` o `-Force`.
10. **Disciplina de GPU de pago (Modal, B3.5):** las mismas reglas que en Scaleway: un paso de pago a la vez, preflight gratuito antes de cada `modal run` (`python infra/modal-train/preflight_modal.py --job <job>`; `modal_app.py` se niega a lanzar sin `preflight_ok.json` para ese job y ese bundle) y OK explícito del usuario. Solo se gasta el crédito Starter del mes (30 $): el peor caso del job tiene que caber en lo que queda según `infra/modal-train/ledger.jsonl`, y tras cada paso se anota en `actual_usd` el gasto real del panel. Las GPU de Modal son interrumpibles: todo job que entrena guarda checkpoints en el Volume y pasa en local una prueba de reanudación tras matar el proceso. Los incidentes se anotan en `LECCIONES_GPU_DE_PAGO.md`.

## 6. Cómo añadir una práctica nueva

1. Carpeta `bX_Y_nombre/` con `run.sh` (idempotente, `--smoke-test` < 30 s, errores claros, salida pegable), `README.md` y código.
2. Salidas JSON/CSV/TXT reales en `artifacts/`. Sin rutas absolutas locales en los artefactos.
3. Añade la fila en el índice del [`README.md`](README.md) (estado ✅/🟡/⬜ y enlace) y los resultados en [`INFORME_RESULTADOS.md`](INFORME_RESULTADOS.md).
4. Documentos del temario en `docs/temario/` y enlazados desde el índice del README.
5. Contenido pensado para Pages: enlaces relativos, fórmulas LaTeX con `$...$` / `$$...$$` (KaTeX), sin rutas `file:///`, y la página añadida a `nav` de `mkdocs.yml`.

## 7. Sitio web (GitHub Pages)

Se genera con **MkDocs Material** (`mkdocs.yml`). `tools/build_site.py` copia los ficheros versionados a `build_src/` (misma estructura, para que
los enlaces relativos de los README funcionen) y compila en `site/`. Las fórmulas LaTeX (`$...$`, `$$...$$`) las renderiza KaTeX mediante
`pymdownx.arithmatex`; los `$$...$$` de una sola línea (p. ej. dentro de listas) se aíslan en la copia de `build_src/`, sin tocar el original.

```bash
pip install -r tools/requirements-site.txt
python tools/build_site.py --strict     # prueba local, resultado en site/
```

**Fuente única del temario: Typst.** Todo el temario (plan de estudios, tronco, cursos, guías, cuadernos de diseño, material de
carrera) se escribe en `docs/pdf/*.typ`. `tools/typst_web.py` (lo llama `build_site.py`) compila desde ahí los **PDF** y las **páginas
del sitio** con la exportación HTML nativa de Typst (`--features html`, versión fijada en `docs/pdf/web.toml` y en `pages.yml`).
Las páginas generadas no se versionan ni se editan; los PDF tampoco se versionan. Las prácticas (labs, Gym, *fire drills*) siguen
siendo código + README: en Typst van como marcador `#practica("ruta/README.md")`, que la web sustituye por el documento real.
El build **falla** si una página generada existe como fichero o si queda Markdown de temario fuera de Typst
(`[guard]` de `web.toml`). Para añadir una página: sección `.typ` + entrada `[[page]]` en `web.toml` + `nav` de `mkdocs.yml`.
Requiere `typst` 0.15.0 en el PATH (o `TYPST=<ruta>`).

Despliegue: workflow `.github/workflows/pages.yml` en cada push a `main` (único workflow permitido; sin coste en repos públicos).
Activar una vez en *Settings → Pages → Build and deployment → Source: GitHub Actions*. Para que una página salga en el menú, añádela a `nav` en `mkdocs.yml`.

## 8. Curso 2 · Agentic MLOps: entorno y límites

- **Entorno:** CPU local (Docker, Kind/Minikube, MLflow, OpenSearch, Prometheus/Grafana) y, para `[LAB]`, Databricks Free Edition / Trial. No usa la GPU.
- **Databricks Free Edition** tiene límites (sin endpoints GPU ni *provisioned throughput*, pocos endpoints de serving, un único endpoint de Vector Search): consulta su página de limitaciones antes de planificar un `[LAB]`.
- **Recursos locales:** Knative + Istio + Seldon + Argo + Crossplane a la vez consumen mucha RAM; en Kind elige una sola ruta de despliegue progresivo por práctica.
- **Seldon Core** (v1/v2) se publica bajo BSL 1.1 desde enero de 2024: no lo uses en producción sin licencia comercial.
- Las prácticas del Curso 2 aún no tienen código ni `artifacts/`; los bloques de código del temario son borradores hasta que se ejecuten con `verify.sh`. Aplican las mismas reglas de la sección 5 (sin resultados simulados, sin secretos, sin gasto implícito).

## 9. Curso 3 · Edge-AI Sub-2-Bit (`B3-Edge`): entorno y límites

- **Entorno:** CPU local `x86_64` (`16 GB+` RAM) + GTX 1050 `sm_61` (`2 GB`) + Android (`Termux` ARM64 NEON / Vulkan + `sysfs`), ejecutado en el repo compañero `edge-ternary-lab` (`0 €`; módulo `E6` opcional en Colab/Kaggle `T4`).
- **Veracidad:** la tabla de Frontera de Pareto del playbook del Curso 3 ([`c3_playbook.typ`](docs/pdf/sections/c3_playbook.typ)) contiene estimaciones orientativas hasta rellenar con mediciones reales en `edge-ternary-lab/bench/results/`; los ejercicios numéricos marcan sus supuestos como *ilustrativos*.
- **Estado (cerrado):** el módulo `E3` se ejecutó en parte con PTQ N3A-1.5 sobre `Gemma 4 E2B` y dio **resultado negativo** (`KLD 1,106`, `SameTop 56,7 %` frente a `Q4_0` oficial `KLD 0,059`). La línea de cuantización ternaria PTQ está cerrada y documentada en [`b3_2_gemma4_edge/README.md`](b3_2_gemma4_edge/README.md) (datos en `artifacts/b3_2_results.json`). No relances `E4B` ni repitas N3A con otros hiperparámetros sin QAT/destilación o bits mixtos; ver la sección "Por qué se cierra esta línea" de esa página.
- **Trampas de entorno (resumen):** `-ngl 0` no evita la GPU (usa `CUDA_VISIBLE_DEVICES=-1`); los binarios del fork PrismML enlazan `libggml-cuda`, así que en contenedor hace falta `--gpus all` aun para tokenizar o cuantizar; el id de `PQ2_0` es `ftype 141` pero **tipo de tensor `142`**; redirige `HF_HOME`/`TMP`/`TEMP`/`TMPDIR` a `D:` (el disco `C:` se llena).

## 10. Frontera con producción (`topology-moe-gateway`)

- Este repositorio es **investigación**; no sirve tráfico ni se despliega desde aquí. El servido vive en `topology-moe-gateway` y su fuente de verdad (tier → modelo → proveedor) es
  `docs/SERVING_MATRIX.md` de ese repo.
- Lo que producción toma de aquí está en [`b3_6_micro_llm_distill/PRODUCTION_CONTRACT.md`](b3_6_micro_llm_distill/PRODUCTION_CONTRACT.md). Si cambias algo que producción consume (adaptadores activos, modelo base,
  parámetros de vLLM o medidas de arranque), actualiza ese contrato en el mismo cambio.
- Los informes de fase (`STAGE*_VERDICT.md`) son históricos: no se reescriben, se les pone un banner si dejan de describir producción.
- El gasto de Modal se reparte en dos ledgers (`infra/modal-train/ledger.jsonl` y `b3_6_micro_llm_distill/ledger_b.jsonl`); suma ambos antes de lanzar un paso de pago.

